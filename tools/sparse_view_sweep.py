"""Sparse-view study: how many 2D slices does BIGUS need?

For each N in --views:
  1. train BIGUS on N evenly spaced slices of a dataset made by tee_to_bigus.py
     (same number of gradient steps and same initial Gaussian budget for every N);
  2. render every held-out slice and score it (PSNR in the fan mask, SSIM, and
     BFS pooled over held-out slices only), using BIGUS's own metric code;
  3. score the non-learned baselines (angular linear blend, nearest view) on the
     same held-out slices.
Results are appended to <out>/results.csv; comparison figures and a plot go to <out>/.

Run from the repo root (needs the MSVC environment for the CUDA kernel):
  .\\run_bigus.bat tools\\sparse_view_sweep.py --data_dir data/TEE_065_rot --views 6 12 18 36 90
"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import main as bigus_main
from arguments import GeneralParams
from argparse import ArgumentParser
from utils.dataset import create_slices
from utils.data_io import read_poses, read_mask
from utils.renderer import Renderer
from trainer.metrics import compute_psnr, compute_ssim, _extract_scr_pairs, _scr_to_bfs
from angular_baseline import predict

FIELDS = ["data", "N", "spacing_deg", "n_eval", "epochs", "steps_per_epoch", "n_gaussians", "train_s",
          "bigus_psnr", "bigus_ssim", "bigus_bfs",
          "linear_psnr", "linear_ssim", "linear_bfs",
          "nearest_psnr", "nearest_ssim", "nearest_bfs"]


def bigus_argv(a, N, run_name):
    pf = min(math.ceil(a.init_pcd_size / N), 10 ** 6)  # same initial budget for every N
    return ["--mode", "train", "--data_dir", a.data_dir, "--run_name", run_name,
            "--split", "even", "--n_train_views", str(N),
            "--epochs", str(a.epochs), "--steps_per_epoch", str(a.steps_per_epoch),
            "--init_pcd_size", str(a.init_pcd_size), "--perframe_points", str(pf),
            "--init_pcd_frames", "100000", "--seed", str(a.seed)] + a.extra


def score(preds, gts, mask):
    """preds/gts: lists of (1, H, W) cuda tensors in [0, 1]. Returns mean PSNR, mean SSIM, pooled BFS."""
    ps, ss, sr, sg = [], [], [], []
    with torch.no_grad():
        for p, g in zip(preds, gts):
            p = p.clamp(0, 1)
            ps.append(compute_psnr(p, g, mask=mask).item())
            ss.append(compute_ssim(p, g).item())
            r, q = _extract_scr_pairs(p, g)
            sr.append(r); sg.append(q)
    bfs = _scr_to_bfs(np.concatenate(sr), np.concatenate(sg))
    return float(np.mean(ps)), float(np.mean(ss)), float(bfs), ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--views", type=int, nargs="+", default=[6, 12, 18, 36, 90])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps_per_epoch", type=int, default=144, help="144 = one pass of the 80%% random split")
    ap.add_argument("--init_pcd_size", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None, help="default: output/sparse_<dataset>")
    ap.add_argument("--retrain", action="store_true", help="retrain even if a checkpoint exists")
    a, a.extra = ap.parse_known_args()

    name = Path(a.data_dir).name
    out = Path(a.out or f"output/sparse_{name}")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(Path(a.data_dir) / "meta.json"))
    sweep, n_all = meta["sweep"], meta["n"]
    deg_per_slice = meta["angle_range"] / n_all if sweep == "rotational" else None
    mask = read_mask(f"{a.data_dir}/mask.png")
    poses = read_poses(f"{a.data_dir}/poses.txt")

    csv_path = out / "results.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for N in a.views:
            run = f"sparse_{name}_N{N}"
            argv = bigus_argv(a, N, run)
            ckpt = Path("output") / run / f"model_epoch_{a.epochs:03d}.pth"
            t0 = time.time()
            if a.retrain or not ckpt.exists():
                print(f"\n######## N = {N}: training ########")
                bigus_main.main(argv)
            train_s = time.time() - t0

            # ---- evaluate held-out slices ----
            parser = ArgumentParser(); gp = GeneralParams(parser)
            cfg = gp.extract(parser.parse_args(argv))
            train_sl, eval_sl = create_slices(f"{a.data_dir}/images", poses=poses, random_seed=a.seed,
                                              split="even", n_train_views=N)
            rend = Renderer(cfg, mask)
            rend.load_model(str(ckpt))
            n_g = int(rend.GM._xyz.shape[0])
            gts = [s.image_cuda for s in eval_sl]
            with torch.no_grad():
                p_bigus = [rend.render(s) for s in eval_sl]
            train_imgs = {s.fid: s.image.numpy() for s in train_sl}
            to_t = lambda x: torch.from_numpy(np.asarray(x, np.float32)).unsqueeze(0).cuda()
            p_lin = [to_t(predict(train_imgs, s.fid, n_all, sweep, "linear")) for s in eval_sl]
            p_nn = [to_t(predict(train_imgs, s.fid, n_all, sweep, "nearest")) for s in eval_sl]
            b = score(p_bigus, gts, mask); l = score(p_lin, gts, mask); n = score(p_nn, gts, mask)

            row = dict(data=name, N=N, spacing_deg=round(meta["angle_range"] / N, 2) if deg_per_slice else "",
                       n_eval=len(eval_sl), epochs=a.epochs, steps_per_epoch=a.steps_per_epoch,
                       n_gaussians=n_g, train_s=round(train_s),
                       bigus_psnr=round(b[0], 3), bigus_ssim=round(b[1], 4), bigus_bfs=round(b[2], 4),
                       linear_psnr=round(l[0], 3), linear_ssim=round(l[1], 4), linear_bfs=round(l[2], 4),
                       nearest_psnr=round(n[0], 3), nearest_ssim=round(n[1], 4), nearest_bfs=round(n[2], 4))
            w.writerow(row); f.flush()
            print(f"\n>>> N={N}: BIGUS {b[0]:.2f} dB / {b[1]:.3f} / BFS {b[2]:.3f} | "
                  f"linear {l[0]:.2f} / {l[1]:.3f} / {l[2]:.3f} | nearest {n[0]:.2f}")

            # ---- comparison figure: held-out slice farthest from any training view ----
            train_fids = sorted(train_imgs)
            def gap(fid):
                d = min(abs(fid - t) for t in train_fids)
                if sweep == "rotational":
                    d = min(d, min(abs(fid - t - n_all) for t in train_fids), min(abs(fid - t + n_all) for t in train_fids))
                return d
            k = max(range(len(eval_sl)), key=lambda i: gap(eval_sl[i].fid))
            panels = [("Ground truth", gts[k]), (f"BIGUS {b[3][k]:.1f} dB", p_bigus[k]),
                      (f"Angular blend {l[3][k]:.1f} dB", p_lin[k]), (f"Nearest view {n[3][k]:.1f} dB", p_nn[k])]
            fig, axs = plt.subplots(1, 4, figsize=(12, 5.2))
            for ax, (t, im) in zip(axs, panels):
                ax.imshow(im.squeeze().clamp(0, 1).cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                ax.set_title(t, fontsize=11); ax.axis("off")
            ang = f", {eval_sl[k].fid * deg_per_slice:.0f}°" if deg_per_slice else ""
            fig.suptitle(f"N = {N} training views — held-out slice {eval_sl[k].fid}{ang} (farthest from training views)")
            fig.tight_layout(); fig.savefig(out / f"compare_N{N:03d}.png", dpi=120); plt.close(fig)
            del rend, p_bigus; torch.cuda.empty_cache()

    plot(csv_path, out)


def plot(csv_path, out):
    rows = list(csv.DictReader(open(csv_path)))
    rows = sorted({int(r["N"]): r for r in rows}.values(), key=lambda r: int(r["N"]))  # last row per N
    Ns = [int(r["N"]) for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m, lab in zip(axs, ["psnr", "ssim", "bfs"], ["PSNR (dB)", "SSIM", "BFS (speckle fidelity)"]):
        for key, name, style in [("bigus", "BIGUS (3DGS)", "o-"), ("linear", "Angular blend", "s--"),
                                 ("nearest", "Nearest view", "^:")]:
            ax.plot(Ns, [float(r[f"{key}_{m}"]) for r in rows], style, label=name)
        ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
        ax.set_xlabel("training views N"); ax.set_ylabel(lab); ax.grid(alpha=.3)
    axs[0].legend()
    fig.suptitle(f"Sparse-view reconstruction on held-out slices ({rows[0]['data']})")
    fig.tight_layout(); fig.savefig(out / "sparse_view_curves.png", dpi=130); plt.close(fig)
    print(f"plot -> {out / 'sparse_view_curves.png'}")


if __name__ == "__main__":
    main()
