"""Per-slice rendering and checkpoint I/O for BIGUS.

The :class:`Renderer` owns a :class:`GaussianModel`, exposes the
init / save / load / resume hooks, and applies the ReLU + Beer-Lambert
gate (``Î = 1 − exp(−γ · ReLU(S))``) on top of the CUDA kernel's raw
signed scattering field.
"""

import os
from datetime import datetime

import torch
import torch.nn as nn

from cuda.gaussian_splatting_wrapper import _last_forward_stats
from utils.gaussian_model import GaussianModel


class Renderer:
    def __init__(self, cfg, mask=None):
        self.cfg = cfg
        self.mask = mask

    def init_training(self, pcd, intensities):
        """Initialize a fresh model from a seed point cloud + intensities."""
        self.GM = GaussianModel(self.cfg)
        self.GM.create_from_pcd(pcd, intensities)
        self.GM.training_setup()

    # ──────────────────────────── Checkpoints ────────────────────────────

    def get_state_dict(self):
        """Return the complete model state dictionary (params + fixed γ)."""
        return {
            'xyz': self.GM._xyz.data,
            'quaternion': self.GM._quaternion.data,
            'scale': self.GM._scale.data,
            'reflectivity': self.GM._reflectivity.data,
            'c_scale': self.GM._c_scale.detach().clone(),
        }

    def get_optimizer_state_dict(self):
        return self.GM.optimizer.state_dict()

    def save_model(self, model_path, epoch, training_state=None):
        """Save a complete checkpoint (model + optimizer + metadata).

        Args:
            model_path: destination path.
            epoch: current epoch number.
            training_state: optional dict with avg_loss / avg_psnr /
                eval_loss / eval_psnr from this epoch.
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.get_state_dict(),
            'optimizer_state_dict': self.get_optimizer_state_dict(),
            'config': vars(self.cfg),
            'timestamp': datetime.now().isoformat(),
        }
        if training_state is not None:
            checkpoint.update({
                'avg_loss': training_state.get('avg_loss'),
                'avg_psnr': training_state.get('avg_psnr'),
                'eval_loss': training_state.get('eval_loss'),
                'eval_psnr': training_state.get('eval_psnr'),
            })

        torch.save(checkpoint, model_path)
        print(f"Checkpoint saved to {model_path} (epoch {epoch})")

    def _restore_render_cfg_from_checkpoint(self, checkpoint):
        """Override the live cfg's render-time knobs with the values saved
        in the checkpoint.

        The kernel reads ``elevation_sigma``, ``kappa_min``,
        ``chi2_2d_thresh``, and ``min_contribution`` from ``self.cfg`` on
        every :func:`bigr_evaluate` call. Without this restoration, a
        checkpoint trained with non-default values would be rendered with
        the live cfg's defaults.

        Falls back to the live cfg if the checkpoint has no saved ``'config'``.
        """
        saved = checkpoint.get('config')
        if saved is None:
            print("  [WARN] Checkpoint has no saved config; "
                  "keeping live render-time hyperparameters "
                  "(elevation_sigma, kappa_min, chi2_2d_thresh, min_contribution).")
            return

        overrides = []
        for key in ('elevation_sigma', 'kappa_min',
                    'chi2_2d_thresh', 'min_contribution'):
            if key not in saved:
                continue
            live = getattr(self.cfg, key, None)
            saved_val = saved[key]
            if live != saved_val:
                setattr(self.cfg, key, saved_val)
                overrides.append((key, live, saved_val))

        if overrides:
            print("  [INFO] Restored render-time cfg from checkpoint "
                  "(live → checkpoint):")
            for key, live, new in overrides:
                print(f"    {key}: {live} → {new}")

    def resume_training(self, checkpoint_path):
        """Resume training from a previously saved checkpoint.

        Restores parameters, optimizer state, and γ. Densification
        accumulators are always re-initialized to zero — they are
        accumulation-period statistics, not durable model state.

        Args:
            checkpoint_path: path to a ``model_epoch_NNN.pth`` file.

        Returns:
            dict with ``'epoch'`` and ``'training_stats'`` from the
            checkpoint.
        """
        print(f"Resuming training from checkpoint: {checkpoint_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location='cuda:0')
        self._restore_render_cfg_from_checkpoint(checkpoint)
        self.GM = GaussianModel(self.cfg)
        model_state = checkpoint['model_state_dict']

        self.GM._xyz = nn.Parameter(model_state['xyz'].cuda().requires_grad_(True))
        self.GM._quaternion = nn.Parameter(model_state['quaternion'].cuda().requires_grad_(True))
        self.GM._scale = nn.Parameter(model_state['scale'].cuda().requires_grad_(True))

        if 'reflectivity' not in model_state:
            raise KeyError(
                "Checkpoint is missing the 'reflectivity' key. BIGUS does not "
                "load older checkpoint formats.")
        self.GM._reflectivity = nn.Parameter(
            model_state['reflectivity'].cuda().requires_grad_(True))

        # γ (c_scale) is fixed, not learned.
        if 'c_scale' in model_state:
            self.GM._c_scale = model_state['c_scale'].cuda().detach().clone()
        else:
            c_scale_fallback = getattr(self.cfg, 'c_scale_fallback', 0.132)
            self.GM._c_scale = torch.tensor([c_scale_fallback], device='cuda')

        # Initialize EA-D densification buffers fresh on resume.
        N = self.GM._xyz.shape[0]
        if self.cfg.enable_densification:
            self.GM.xyz_gradient_accum = torch.zeros((N, 1), device="cuda")
            self.GM.xyz_gradient_dir_accum = torch.zeros((N, 3), device="cuda")
            self.GM.error_attribution_accum = torch.zeros((N, 1), device="cuda")
            self.GM.denom = torch.zeros((N, 1), device="cuda")
            self.GM.birth_epoch = torch.full((N,), -1, device="cuda", dtype=torch.long)
            self.GM._total_companions_spawned = 0
            print("  Initialized EA-D densification buffers")
        else:
            self.GM.xyz_gradient_accum = None
            self.GM.xyz_gradient_dir_accum = None
            self.GM.error_attribution_accum = None
            self.GM.denom = None
            self.GM.birth_epoch = None
            self.GM._total_companions_spawned = 0

        print(f"Restored {self.GM._xyz.shape[0]} Gaussians from checkpoint")

        self.GM.training_setup()
        self.GM.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Previous training statistics — Avg Loss: "
              f"{checkpoint.get('avg_loss', 'N/A')}, "
              f"Avg PSNR: {checkpoint.get('avg_psnr', 'N/A')}")

        return {
            'epoch': checkpoint['epoch'],
            'training_stats': {
                'avg_loss': checkpoint.get('avg_loss'),
                'avg_psnr': checkpoint.get('avg_psnr'),
                'eval_loss': checkpoint.get('eval_loss'),
                'eval_psnr': checkpoint.get('eval_psnr'),
            },
        }

    def load_model(self, model_path):
        """Load a model for inference / evaluation (no optimizer state).

        Args:
            model_path: path to ``model_epoch_NNN.pth``.

        Raises:
            FileNotFoundError: if ``model_path`` does not exist.
            KeyError: if the checkpoint lacks ``'reflectivity'`` (BIGUS
                does not support older checkpoint formats).
        """
        print(f"Loading model from: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        checkpoint = torch.load(model_path, map_location='cuda:0')
        self._restore_render_cfg_from_checkpoint(checkpoint)

        if not hasattr(self, 'GM'):
            self.GM = GaussianModel(self.cfg)

        model_state = checkpoint['model_state_dict']
        self.GM._xyz = nn.Parameter(model_state['xyz'].cuda(), requires_grad=False)
        self.GM._quaternion = nn.Parameter(model_state['quaternion'].cuda(), requires_grad=False)
        self.GM._scale = nn.Parameter(model_state['scale'].cuda(), requires_grad=False)

        if 'reflectivity' not in model_state:
            raise KeyError(
                "Checkpoint is missing the 'reflectivity' key. BIGUS does not "
                "load older checkpoint formats.")
        self.GM._reflectivity = nn.Parameter(
            model_state['reflectivity'].cuda(), requires_grad=False)

        if 'c_scale' in model_state:
            self.GM._c_scale = model_state['c_scale'].cuda().detach().clone()
        else:
            c_scale_fallback = getattr(self.cfg, 'c_scale_fallback', 0.132)
            self.GM._c_scale = torch.tensor([c_scale_fallback], device='cuda')

        epoch = checkpoint.get('epoch', 'unknown')
        print(f"Model loaded from epoch {epoch}  ({self.GM._xyz.shape[0]} Gaussians)")
        if 'avg_loss' in checkpoint and 'avg_psnr' in checkpoint:
            print(f"  Training stats — Avg Loss: {checkpoint['avg_loss']:.4f}, "
                  f"Avg PSNR: {checkpoint['avg_psnr']:.2f}")

    # ─────────────────────────── Rendering ────────────────────────────

    def render(self, slice):
        """Render a single Slice to a ``(1, H, W)`` image in [0, 1].

        Composes the signed BIG-R scattering field with the ReLU-gated
        Beer-Lambert saturation:  ``Î = 1 − exp(−γ · ReLU(S))``.

        Args:
            slice: a :class:`~utils.slice.Slice` whose ``W2P`` and image
                dimensions are read.

        Returns:
            torch.Tensor of shape ``(1, H, W)`` clamped to [0, 1].
        """
        W2P = slice.W2P
        H, W = slice.H, slice.W

        S_map = self.GM.render_scattering_field(W2P, img_W=W, img_H=H)

        # ── Side-channel diagnostics for per-render logging ──
        # All operations on detached tensors — no autograd interference.
        with torch.no_grad():
            S_det = S_map.detach()
            n_pix = S_det.numel()
            self._last_render_diag = {
                'M_active':       _last_forward_stats.get('M_active', 0),
                'M_total':        _last_forward_stats.get('M_total', 0),
                'active_indices': _last_forward_stats.get('active_indices', None),
                'S_map_mean':     S_det.mean().item(),
                'S_map_std':      S_det.std().item(),
                'S_map_min':      S_det.min().item(),
                'S_map_max':      S_det.max().item(),
                'pct_positive':   (S_det > 0).sum().item() / max(n_pix, 1) * 100,
                'pct_negative':   (S_det < 0).sum().item() / max(n_pix, 1) * 100,
            }

        # Signed accumulation → ReLU gate → Beer-Lambert saturation:
        #   ĉ = 1 − exp(−γ · ReLU(S))
        rendered_flat = 1.0 - torch.exp(-self.GM._c_scale * torch.relu(S_map))

        # Zero out non-anatomy pixels.
        if self.mask is not None:
            mask_flat = self.mask.flatten().to(rendered_flat.device).float()
            rendered_flat = rendered_flat * mask_flat

        rendered = rendered_flat.view(H, W).unsqueeze(0)  # (1, H, W)
        return torch.clamp(rendered, 0.0, 1.0)
