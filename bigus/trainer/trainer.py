"""Training orchestration loop for BIGUS.

:class:`GaussianTrainer` runs the per-epoch train / optional eval /
EA-D densification loop and ends with a full final evaluation.
"""

import os
import tqdm
import time
import torch
import numpy as np
from datetime import datetime
from pathlib import Path

from utils.data_io import (
    read_poses, read_mask, get_checkpoint_info, load_pcd_ply, write_pcd_ply,
)
from utils.dataset import (
    create_slices, load_validation_slices, shuffle_slices,
    compute_mean_gt_intensity,
)
from utils.initialization import create_init_pcd
from utils.viz import save_render
from utils.renderer import Renderer
from trainer.losses import Loss
from trainer.metrics import compute_psnr
from trainer.evaluation import run_final_evaluation
from trainer.reporting import write_training_log

class GaussianTrainer:
    def __init__(self, cfg):

        self.cfg = cfg

        # Create unique experiment folder
        self._setup_experiment_folder()

        self.poses = read_poses(self.cfg.data_dir + "/poses.txt") if self.cfg.isPosed else []
        self.mask = read_mask(self.cfg.data_dir + "/mask.png") if self.cfg.isCurvilinear else None
        
        self.renderer = Renderer(self.cfg, self.mask)
        
        # Initialize loss function with mask for mask-aware computation
        self.loss_fn = Loss(cfg=self.cfg, mask=self.mask)
        
        # For tracking experiment metrics
        self.initial_num_gaussians = None
        self.final_train_psnr = None
        self.final_eval_psnr = None
        self.final_val_psnr = {}  # per-validation-set PSNR: {name: psnr}
        self.epoch_wall_times = []  # list of (epoch, cumulative_seconds)

        # Parse external validation directories
        self.val_sets = {}  # {name: list[Slice]}
        val_dirs_str = getattr(self.cfg, 'val_dirs', '')
        if val_dirs_str:
            for val_dir in val_dirs_str.split(','):
                val_dir = val_dir.strip()
                if not val_dir:
                    continue
                # parent/name keys avoid collisions when the basename is shared.
                p = Path(val_dir)
                val_name = f"{p.parent.name}_{p.name}" if p.parent.name else p.name
                if val_name in self.val_sets:
                    val_name = val_dir.replace('/', '_').replace('.', '').strip('_')
                print(f"Loading external validation set: {val_name} from {val_dir}")
                val_slices = load_validation_slices(val_dir)
                self.val_sets[val_name] = val_slices
                print(f"  Loaded {len(val_slices)} validation slices from {val_name}")
        
        self.use_external_val = len(self.val_sets) > 0
    
    def _setup_experiment_folder(self):
        """Create a unique folder for this experiment.

        Folder name is ``cfg.run_name`` if set, otherwise
        ``<data_name>_<timestamp>``. The full run config is saved in each
        checkpoint and printed to ``training_log.txt`` for tracking.
        """
        run_name = getattr(self.cfg, 'run_name', '').strip()
        if not run_name:
            data_name = Path(self.cfg.data_dir).name or "run"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"{data_name}_{timestamp}"

        experiment_dir = Path(self.cfg.output_dir) / run_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.output_dir = str(experiment_dir)

        print(f"\n{'='*80}")
        print(f"Experiment folder: {experiment_dir}")
        print(f"{'='*80}\n")
        
    def train(self):
        
        # Split frames/slices into training and evaluation sets
        if self.use_external_val:
            # External validation: use ALL slices for training (no holdout)
            self.slices, _ = create_slices(
                self.cfg.data_dir + "/images", 
                poses=self.poses if self.cfg.isPosed else None, 
                train_ratio=1.0, 
                random_seed=self.cfg.seed,
                slice_mode=self.cfg.slice_mode,
                pose_jitter_deg=self.cfg.pose_jitter_deg
            )
            self.eval_slices = []
            val_info = ", ".join(f"{n}={len(s)}" for n, s in self.val_sets.items())
            print(f"Training on ALL {len(self.slices)} slices (no holdout split).")
            print(f"External validation sets: {val_info}")
        else:
            self.slices, self.eval_slices = create_slices(
                self.cfg.data_dir + "/images", 
                poses=self.poses if self.cfg.isPosed else None, 
                train_ratio=0.8, 
                random_seed=self.cfg.seed,
                slice_mode=self.cfg.slice_mode,
                pose_jitter_deg=self.cfg.pose_jitter_deg,
                split=self.cfg.split,
                n_train_views=self.cfg.n_train_views,
            )
            print(f"Training on {len(self.slices)} slices, evaluating on {len(self.eval_slices)} slices.")
        
        start_epoch = 0
        training_state = None
        
        if self.cfg.load_checkpoint:
            checkpoint_path = self.cfg.checkpoint_path
            checkpoint_info = get_checkpoint_info(checkpoint_path)
            if checkpoint_info:
                print(f"Loading checkpoint: {checkpoint_path}")
                print(f"Checkpoint Info:")
                print(f"  - Epoch: {checkpoint_info['epoch']}")
                print(f"  - Avg Loss: {checkpoint_info.get('avg_loss', 'N/A')}")
                print(f"  - Avg PSNR: {checkpoint_info.get('avg_psnr', 'N/A')}")
                print(f"  - File Size: {checkpoint_info['file_size_mb']:.2f} MB")

            training_state = self.renderer.resume_training(checkpoint_path)
            start_epoch = training_state['epoch']

        else:
            # Load or build the initial point cloud.
            init_pcd_path = os.path.join(self.cfg.output_dir, "init_pcd.ply")
            if self.cfg.usePrevPCD and os.path.exists(init_pcd_path):
                self.init_pcd, self.init_colors = load_pcd_ply(init_pcd_path)
            else:
                self.init_pcd, self.init_colors = create_init_pcd(
                    self.slices,
                    nFrames=self.cfg.init_pcd_frames,
                    nPoints=self.cfg.init_pcd_size, 
                    fPoints=self.cfg.perframe_points, 
                    mask=self.mask if self.cfg.isCurvilinear else None, 
                    random_seed=self.cfg.seed,
                    cross_slice_dedup=self.cfg.cross_slice_dedup,
                    dedup_min_distance=self.cfg.dedup_min_distance
                )
            
                if self.cfg.SavePCDPly:
                    write_pcd_ply(os.path.join(self.cfg.output_dir, "init_pcd.ply"), self.init_pcd, self.init_colors)
                
            self.renderer.init_training(self.init_pcd, self.init_colors)
            self.initial_num_gaussians = self.renderer.GM._xyz.shape[0]
        
        # ── Compute mean GT intensity and set c_scale analytically ──
        mean_gt = compute_mean_gt_intensity(self.slices, mask=self.mask)
        print(f"\n  Mean GT intensity (training data, masked): {mean_gt:.6f}")
        self.renderer.GM.set_c_scale(mean_gt)
            
        # Advance the shuffle RNG state to match the per-epoch seeding
        # used inside the main loop below (`seed + epoch`), so a resumed
        # run visits the same slice order as continuous training.
        for i in range(0, start_epoch):
            self.slices = shuffle_slices(self.slices, seed=self.cfg.seed + i)

        training_start_time = time.time()

        for epoch in range(start_epoch, self.cfg.epochs):

            self.renderer.GM.update_learning_rate(epoch)
            if epoch == 0 or (epoch + 1) % 25 == 0:
                lrs = {pg['name']: pg['lr'] for pg in self.renderer.GM.optimizer.param_groups}
                lr_str = ', '.join(f"{k}={v:.2e}" for k, v in lrs.items())
                c_val = self.renderer.GM._c_scale.item()
                print(f"  LR: {lr_str}  |  c_scale(fixed)={c_val:.4f}")

            print(f"Epoch {epoch+1}/{self.cfg.epochs}")

            self.slices = shuffle_slices(self.slices, seed=self.cfg.seed + epoch)

            # EA-D: reset gradient accumulators at epoch start.
            if self.cfg.enable_densification:
                self.renderer.GM.reset_densification_stats()
            
            epoch_loss = 0.0
            epoch_psnr = 0.0

            # Optionally cycle the (shuffled) slices to a fixed number of steps,
            # so sparse-view runs get as many updates per epoch as dense ones.
            epoch_slices = self.slices
            steps = getattr(self.cfg, 'steps_per_epoch', 0)
            if steps and steps > len(self.slices):
                reps = -(-steps // len(self.slices))  # ceil
                epoch_slices = []
                for r in range(reps):
                    epoch_slices += shuffle_slices(self.slices, seed=self.cfg.seed + epoch * 1000 + r)
                epoch_slices = epoch_slices[:steps]
            n_slices = len(epoch_slices)

            iter_bar = tqdm.tqdm(
                epoch_slices,
                desc="Training slices"
            )
            
            for slice_idx, slice in enumerate(iter_bar):

                psnr, loss, rendered_image = self.train_step(slice)

                if self.cfg.save_renders and (slice_idx % self.cfg.render_save_interval == 0):
                    fname = f"epoch_{epoch+1:03d}_slice_{slice.fid:04d}_loss_{loss:.4f}_psnr_{psnr:.2f}.png"
                    save_render(
                            rendered_image, slice.image, fname, "train", self.cfg.output_dir
                    )

                epoch_loss += loss
                epoch_psnr += psnr

                # enumerate index, not iter_bar.n (which lags refresh and would skew the running average).
                iter_bar.set_postfix({
                    "loss": f"{loss:.4f}",
                    "psnr": f"{psnr:.2f}",
                    "avg_loss": f"{epoch_loss / (slice_idx + 1):.4f}",
                    "avg_psnr": f"{epoch_psnr / (slice_idx + 1):.2f}"
                })
                
            print(f"Epoch {epoch+1} Summary - Avg Loss: {epoch_loss / n_slices:.4f}, Avg PSNR: {epoch_psnr / n_slices:.2f}")
            
            # Overwritten each epoch; final epoch's value is what we keep.
            self.final_train_psnr = epoch_psnr / n_slices

            # ==================== Evaluation (BEFORE densification) ====================
            # Eval must run before densification so eval PSNR reflects the
            # trained model, not a post-disruption snapshot.
            checkpoint_training_state = {
                'avg_loss': epoch_loss / n_slices,
                'avg_psnr': epoch_psnr / n_slices,
                'n_gaussians': self.renderer.GM._xyz.shape[0]
            }
            
            if self.cfg.eval:
                
                if self.use_external_val:
                    # ── External validation sets ──
                    for val_name, val_slices in self.val_sets.items():
                        val_loss = 0.0
                        val_psnr = 0.0
                        n_val = len(val_slices)
                        
                        print(f"Evaluating on external val set '{val_name}' ({n_val} slices)...")
                        val_bar = tqdm.tqdm(val_slices, desc=f"Val [{val_name}]")
                        
                        for vi, vslice in enumerate(val_bar):
                            psnr, loss, rendered_image = self.eval_step(vslice)
                            val_loss += loss
                            val_psnr += psnr
                            
                            if vi % 10 == 0:
                                fname = f"epoch_{epoch+1:03d}_val_{val_name}_slice_{vslice.fid:04d}_psnr_{psnr:.2f}.png"
                                save_render(
                                    rendered_image, vslice.image, fname, "eval", self.cfg.output_dir
                                )
                            
                            val_bar.set_postfix({
                                "val_loss": f"{loss:.4f}",
                                "avg_val_psnr": f"{val_psnr / (vi + 1):.2f}"
                            })
                        
                        avg_val_psnr = val_psnr / n_val
                        avg_val_loss = val_loss / n_val
                        print(f"  Val [{val_name}] - Avg Loss: {avg_val_loss:.4f}, Avg PSNR: {avg_val_psnr:.2f}")
                        
                        self.final_val_psnr[val_name] = avg_val_psnr
                        checkpoint_training_state[f'val_loss_{val_name}'] = avg_val_loss
                        checkpoint_training_state[f'val_psnr_{val_name}'] = avg_val_psnr
                    
                    # Use average across all val sets as the main eval PSNR
                    if self.final_val_psnr:
                        self.final_eval_psnr = np.mean(list(self.final_val_psnr.values()))
                        checkpoint_training_state['eval_psnr'] = self.final_eval_psnr
                        checkpoint_training_state['eval_loss'] = np.mean([
                            checkpoint_training_state[f'val_loss_{n}'] for n in self.val_sets
                        ])
                    
                    torch.cuda.empty_cache()
                    
                else:
                    # ── Holdout evaluation ──
                    n_eval_slices = len(self.eval_slices)

                    if n_eval_slices == 0:
                        print(f"Skipping per-epoch eval (no held-out slices).")
                    else:
                        eval_loss = 0.0
                        eval_psnr = 0.0
                        print(f"Evaluating on {n_eval_slices} evaluation slices...")
                        eval_bar = tqdm.tqdm(self.eval_slices, desc="Evaluation slices")

                        for eval_slice_idx, slice in enumerate(eval_bar):

                            psnr, loss, rendered_image = self.eval_step(slice)
                            eval_loss += loss
                            eval_psnr += psnr

                            if eval_slice_idx % 10 == 0:
                                fname = f"epoch_{epoch+1:03d}_eval_slice_{slice.fid:04d}_loss_{loss:.4f}_psnr_{psnr:.2f}.png"
                                save_render(
                                        rendered_image, slice.image, fname, "eval", self.cfg.output_dir
                                )

                            eval_bar.set_postfix({
                                "eval_loss": f"{loss:.4f}",
                                "eval_psnr": f"{psnr:.2f}",
                                "avg_eval_loss": f"{eval_loss / (eval_slice_idx + 1):.4f}",
                                "avg_eval_psnr": f"{eval_psnr / (eval_slice_idx + 1):.2f}"
                            })

                        print(f"Evaluation after Epoch {epoch+1} - Avg Loss: {eval_loss / n_eval_slices:.4f}, Avg PSNR: {eval_psnr / n_eval_slices:.2f}")

                        self.final_eval_psnr = eval_psnr / n_eval_slices
                        checkpoint_training_state['eval_loss'] = eval_loss / n_eval_slices
                        checkpoint_training_state['eval_psnr'] = eval_psnr / n_eval_slices

                        torch.cuda.empty_cache()

            # ==================== EA-D: Error-Attributed Densification ====================
            # Runs AFTER eval so eval metrics are clean, BEFORE checkpoint save so
            # the saved model reflects post-densification state.
            if self.cfg.enable_densification:

                current_epoch = epoch + 1  # 1-indexed for schedule comparison
                densify_epoch = (current_epoch >= self.cfg.densify_from_epoch and
                                 current_epoch % self.cfg.densification_epoch_interval == 0)
                in_densify_window = current_epoch <= getattr(self.cfg, 'densify_until_epoch', 80)
                in_prune_window = current_epoch <= getattr(self.cfg, 'prune_until_epoch', 120)

                # Never densify after the final epoch: the new Gaussians would be
                # untrained when the final evaluation renders (hurts short runs).
                is_last_epoch = current_epoch == self.cfg.epochs
                if densify_epoch and (in_densify_window or in_prune_window) and not is_last_epoch:
                    print(f"  EA-D densification at epoch {current_epoch}...")
                    scene_extent = self.renderer.GM.get_scene_extent()
                    densify_stats = self.renderer.GM.densify_and_prune(
                        epoch=current_epoch,
                        scene_extent=scene_extent
                    )
                    checkpoint_training_state['n_gaussians'] = self.renderer.GM._xyz.shape[0]
                else:
                    # Still reset stats each epoch so accumulators don't grow unbounded.
                    self.renderer.GM.reset_densification_stats()

            elapsed = time.time() - training_start_time
            self.epoch_wall_times.append((epoch + 1, elapsed))

            # Save every Nth epoch + the final one, to keep disk usage bounded.
            save_every = max(1, getattr(self.cfg, 'checkpoint_save_every', 1))
            is_final = (epoch + 1 == self.cfg.epochs)
            if (epoch + 1) % save_every == 0 or is_final:
                ckpt_path = os.path.join(
                    self.cfg.output_dir, f"model_epoch_{epoch+1:03d}.pth")
                self.renderer.save_model(ckpt_path, epoch + 1, checkpoint_training_state)

        # Training completed — write the per-run training log.
        self.log_training_results()

        # ── Final Evaluation: render ALL slices, generate triptych frames & video ──
        # Runs unconditionally (regardless of save_renders setting)
        run_final_evaluation(
            renderer=self.renderer,
            slices=self.slices,
            eval_slices=self.eval_slices,
            mask=self.mask,
            output_dir=self.cfg.output_dir,
            val_sets=self.val_sets if self.use_external_val else None,
        )

    def log_training_results(self):
        """Write the per-run training log (delegates to ``trainer.reporting``)."""
        write_training_log({
            'cfg':                   self.cfg,
            'initial_num_gaussians': self.initial_num_gaussians,
            'final_num_gaussians':   self.renderer.GM._xyz.shape[0],
            'final_train_psnr':      self.final_train_psnr,
            'final_eval_psnr':       self.final_eval_psnr,
            'final_val_psnr':        self.final_val_psnr,
            'use_external_val':      self.use_external_val,
            'val_sets':              self.val_sets,
            'epoch_wall_times':      self.epoch_wall_times,
        })

    def train_step(self, slice):
        self.renderer.GM.optimizer.zero_grad()

        rendered_image = self.renderer.render(slice)  # (1, H, W)
        gt_image = slice.image_cuda

        rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
        gt_image = torch.clamp(gt_image, 0.0, 1.0)

        loss_dict = self.loss_fn(rendered_image, gt_image)
        total_loss = loss_dict['loss']
        total_loss.backward()

        # EA-D accumulation must run BEFORE optimizer.step / zero_grad clear the gradients.
        if self.cfg.enable_densification:
            self.renderer.GM.add_densification_stats()

        # Gradient clipping to prevent divergence.
        all_params = []
        for param_group in self.renderer.GM.optimizer.param_groups:
            all_params.extend(param_group['params'])
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)

        self.renderer.GM.optimizer.step()

        # Hard clamp parameters after step to prevent extreme values.
        with torch.no_grad():
            # log(0.1) to log(100) → real scales 0.1 to 100.
            self.renderer.GM._scale.clamp_(-2.3, 4.6)
            self.renderer.GM._reflectivity.clamp_(
                self.cfg.reflectivity_clamp_min,
                self.cfg.reflectivity_clamp_max,
            )
            # c_scale is fixed; no clamping needed.

        # Mask-aware PSNR (anatomy pixels only).
        psnr = compute_psnr(rendered_image, gt_image, mask=self.mask)

        return psnr.item(), total_loss.item(), rendered_image.detach()

    def eval_step(self, slice):
        with torch.no_grad():
            rendered_image = self.renderer.render(slice)  # (1, H, W)
            gt_image = slice.image_cuda

            rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
            gt_image = torch.clamp(gt_image, 0.0, 1.0)

            loss_dict = self.loss_fn(rendered_image, gt_image)
            total_loss = loss_dict['loss']

            # Mask-aware PSNR (anatomy pixels only).
            psnr = compute_psnr(rendered_image, gt_image, mask=self.mask)

            return psnr.item(), total_loss.item(), rendered_image
    
    def evaluate(self):
        """``--mode eval`` entry: load a checkpoint and run the full evaluation.

        Loads ``cfg.eval_model_path`` into the renderer, reconstructs the
        train/eval split with the same seed and slice_mode as training, and
        runs :func:`run_final_evaluation` so the eval-only run produces the
        same PSNR/SSIM CSV, per-slice triptychs, summary, and video as a
        training run's final evaluation.
        """
        print(f"Evaluating using model from {self.cfg.eval_model_path}")
        self.renderer.load_model(self.cfg.eval_model_path)

        self.slices, self.eval_slices = create_slices(
            self.cfg.data_dir + "/images",
            poses=self.poses if self.cfg.isPosed else None,
            train_ratio=0.8,
            random_seed=self.cfg.seed,
            slice_mode=self.cfg.slice_mode,
            pose_jitter_deg=self.cfg.pose_jitter_deg,
            split=self.cfg.split,
            n_train_views=self.cfg.n_train_views,
        )

        if not self.eval_slices:
            print("No evaluation slices found — the dataset needs enough slices "
                  "for an 80/20 holdout split.")
            return

        print(f"Evaluating on {len(self.eval_slices)} held-out slices "
              f"({len(self.slices)} train slices included in the final report).")

        run_final_evaluation(
            renderer=self.renderer,
            slices=self.slices,
            eval_slices=self.eval_slices,
            mask=self.mask,
            output_dir=self.cfg.output_dir,
        )
    
