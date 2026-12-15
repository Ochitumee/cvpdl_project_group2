"""4D BIGUS: one Gaussian model per heartbeat frame, warm-started from the previous frame.

Frame 0 is trained from scratch. Frame t > 0 starts from the Gaussians of frame t-1 and is
refined for a few steps. With --motion, the Gaussians are first moved by a smooth 3D motion field
learned from the images (motion_field.py), then refined; the field is saved for label tracking.
The number of Gaussians is fixed, so Gaussian i keeps its identity
through the whole heartbeat (no densification or pruning).

Input: volumes.npz from tools/echoxflow_to_volumes.py. Each frame is cut into 180 slices (1 degree
apart) around the probe axis; N evenly spaced ones are used for training, the rest for testing.

  .\\run_bigus.bat tools\\train_4d.py --data data/echo4d_8d864b48 --out output/4d_warm
  --mode scratch trains every listed frame from scratch with --steps steps (the comparison).
"""
import argparse, csv, json, sys, time
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch

from arguments import GeneralParams
from utils.renderer import Renderer
from utils.slice import Slice
from trainer.losses import Loss
from sparse_view_sweep import score
from angular_baseline import predict
from motion_field import fit_motion, grid_at
from tee_to_bigus import plane_poses, sample

N_ALL = 180


def slice_frame(vol, poses, W, H, ids):
    return {i: np.clip(sample(vol, poses[i], W, H, 1) / 255, 0, 1).astype(np.float32) for i in ids}


def seed_cloud(imgs, poses, mask, n, rng):
    """Random in-sector pixels of the training slices -> (n, 3) points and intensities."""
    ids = sorted(imgs); v, u = np.nonzero(mask); pts, val = [], []
    for k, i in enumerate(ids):
        m = n // len(ids) + (k < n % len(ids))
        s = rng.choice(len(v), m, replace=m > len(v))
        p = np.stack([u[s], v[s], np.zeros(m), np.ones(m)])
        pts.append((poses[i] @ p)[:3].T); val.append(imgs[i][v[s], u[s]])
    return (torch.tensor(np.concatenate(pts), dtype=torch.float32).cuda(),
            torch.tensor(np.concatenate(val), dtype=torch.float32).cuda())


def train(rend, loss_fn, cfg, slices, steps, lr_mult, rng):
    """`steps` updates over shuffled slices; learning rates decay smoothly to 10%."""
    gm = rend.GM
    gm.training_setup()
    base = [g["lr"] * lr_mult for g in gm.optimizer.param_groups]
    order = []
    for k in range(steps):
        for g, b in zip(gm.optimizer.param_groups, base):
            g["lr"] = b * 0.1 ** (k / steps)
        if not order:
            order = list(rng.permutation(len(slices)))
        s = slices[order.pop()]
        loss = loss_fn(rend.render(s).unsqueeze(0), s.image_cuda.unsqueeze(0))["loss"]
        gm.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gm.optimizer.step()
        with torch.no_grad():
            gm._reflectivity.clamp_(cfg.reflectivity_clamp_min, cfg.reflectivity_clamp_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["warm", "scratch"], default="warm")
    ap.add_argument("--frames", type=int, nargs="*", help="default: all")
    ap.add_argument("--views", type=int, default=36)
    ap.add_argument("--n_gauss", type=int, default=131072)
    ap.add_argument("--init_scale", type=float, default=8.0, help="initial Gaussian size in pixels")
    ap.add_argument("--steps0", type=int, default=3000, help="steps for a from-scratch first frame (warm mode)")
    ap.add_argument("--steps", type=int, default=400, help="steps per warm frame, or per frame in scratch mode")
    ap.add_argument("--warm_lr", type=float, default=1.0)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--motion_steps", type=int, default=60)
    ap.add_argument("--smooth", type=float, default=2e-4)
    ap.add_argument("--grid", type=int, default=16, help="control-grid spacing in voxels")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)

    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    cfg.init_sx = cfg.init_sy = cfg.init_sz = a.init_scale
    cfg.enable_densification = False
    V = np.load(Path(a.data) / "volumes.npz")["vol"].astype(np.float32)
    W, H, poses = plane_poses(V.shape[1:], "rotational", N_ALL, 180)
    tr_ids = np.round(np.linspace(0, N_ALL, a.views, endpoint=False)).astype(int).tolist()
    te_ids = [i for i in range(N_ALL) if i not in tr_ids]
    mask_np = np.mean([sample(V[0], poses[i], W, H, 1) > 0 for i in range(0, N_ALL, 5)], 0) >= 0.05
    mask = torch.from_numpy(mask_np)
    rend, loss_fn = Renderer(cfg, mask), Loss(cfg, mask).cuda()
    to_t = lambda x: torch.from_numpy(np.asarray(x, np.float32))[None].cuda()

    fields = ["frame", "mode", "steps", "n_gauss", "train_s", "psnr", "ssim", "bfs",
              "blend_psnr", "blend_ssim", "blend_bfs", "start_psnr", "moved_psnr", "motion_s"]
    f = open(out / "metrics.csv", "w", newline=""); w = csv.DictWriter(f, fields); w.writeheader()
    frames = a.frames or list(range(len(V)))
    for k, t in enumerate(frames):
        torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
        img = slice_frame(V[t], poses, W, H, range(N_ALL))
        mk = lambda i: Slice(i, torch.from_numpy(img[i]), torch.tensor(poses[i], dtype=torch.float32))
        tr, te = [mk(i) for i in tr_ids], [mk(i) for i in te_ids]
        imgs = {i: img[i] for i in tr_ids}; gts = [s.image_cuda for s in te]
        fresh = k == 0 or a.mode == "scratch"
        start = moved = float("nan"); motion_s = 0.0
        if fresh:
            rend.init_training(*seed_cloud(imgs, poses, mask_np, a.n_gauss, rng))
            if k == 0:      # fixed for the whole sequence, so brightness means the same in every frame
                gamma_mean = float(np.mean([im[mask_np].mean() for im in imgs.values()]))
            rend.GM.set_c_scale(gamma_mean)
        else:
            with torch.no_grad():
                start = score([rend.render(s) for s in te], gts, mask)[0]
            if a.motion:
                t0 = time.time()
                grid = fit_motion(rend, cfg, tr, V.shape[1:], rng, steps=a.motion_steps, smooth=a.smooth, spacing=a.grid)
                with torch.no_grad():
                    rend.GM._xyz.add_(grid_at(grid, V.shape[1:], rend.GM._xyz))
                    torch.cuda.synchronize(); motion_s = time.time() - t0
                    moved = score([rend.render(s) for s in te], gts, mask)[0]
                torch.save(grid.cpu(), out / f"motion_{t:02d}.pt")      # frame t-1 -> t, in voxels
        steps = a.steps0 if (k == 0 and a.mode == "warm") else a.steps
        torch.cuda.synchronize(); t0 = time.time()
        train(rend, loss_fn, cfg, tr, steps, 1.0 if fresh else a.warm_lr, rng)
        torch.cuda.synchronize(); dt = time.time() - t0
        with torch.no_grad():
            s = score([rend.render(x) for x in te], gts, mask)
        b = score([to_t(predict(imgs, i, N_ALL)) for i in te_ids], gts, mask)
        row = dict(frame=t, mode="scratch" if fresh else "warm", steps=steps, n_gauss=len(rend.GM._xyz),
                   train_s=dt, psnr=s[0], ssim=s[1], bfs=s[2],
                   blend_psnr=b[0], blend_ssim=b[1], blend_bfs=b[2], start_psnr=start,
                   moved_psnr=moved, motion_s=motion_s)
        w.writerow({q: round(x, 4) if isinstance(x, float) else x for q, x in row.items()}); f.flush()
        torch.save({q: x.cpu() for q, x in rend.get_state_dict().items()}, out / f"frame_{t:02d}.pt")
        print(f">>> frame {t:2d} {row['mode']:7s} {steps} steps {dt:.0f}s | held-out {s[0]:.2f} dB / {s[1]:.3f} / "
              f"BFS {s[2]:.3f} (start {start:.2f}, moved {moved:.2f}) | blend {b[0]:.2f} / {b[1]:.3f} / {b[2]:.3f}", flush=True)


if __name__ == "__main__":
    main()
