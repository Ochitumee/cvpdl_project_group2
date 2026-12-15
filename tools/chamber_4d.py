"""Predict the beating left-ventricle chamber from the 4D Gaussians and a few labeled slices.

Every Gaussian gets one extra number q: "am I inside the chamber?". BIGUS's own kernel draws it,
    P(pixel) = sum_i sigmoid(q_i) w_i / sum_i w_i      (w_i = BIG-R weight of Gaussian i),
and q is fitted to the labeled slices only; shapes and positions of the Gaussians stay as the
images made them. Rendering P on a stack of parallel planes gives a 3D chamber and its volume.

  ours   labels on --label_views slices of every frame
  prop   labels on --label_views slices of the listed --key_frames only; the other frames reuse
         the q of the nearest earlier key frame, carried by the moving Gaussians
Baselines from the same labeled slices, without Gaussians:
  shape  blend the labeled outlines (signed distance) in angle, as in angular_baseline.py
  hold   copy the key-frame shape to the other frames (what "prop" must beat)

  .\\run_bigus.bat tools\\chamber_4d.py --data data/echo4d_8d864b48 --model output/4d_warm
"""
import argparse, csv, json, sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch
import torch.nn.functional as F

from arguments import GeneralParams
from cuda.gaussian_splatting_wrapper import bigr_evaluate
from mesh_tools import shape_blend
from tee_to_bigus import plane_poses, sample

EPS = 1e-4


def draw(g, value, P2W, W, H, cfg):
    """Sum of value_i * w_i per pixel on the plane P2W."""
    W2P = torch.linalg.inv(torch.as_tensor(P2W, dtype=torch.float32)).cuda()
    return bigr_evaluate(g["xyz"], g["quaternion"], g["scale"], value, W2P, sigma_E=cfg.elevation_sigma,
                         img_W=W, img_H=H, kappa_min=cfg.kappa_min,
                         min_contribution=cfg.min_contribution, chi2_2d_thresh=cfg.chi2_2d_thresh).view(H, W)


def fit_q(g, labels, poses, W, H, cfg, steps, lr=0.2):
    one = torch.ones(len(g["xyz"]), device="cuda")
    data = []
    for i, m in labels.items():
        with torch.no_grad():
            d = draw(g, one, poses[i], W, H, cfg)
        data.append((poses[i], torch.from_numpy(m.astype(np.float32)).cuda(), d, d > EPS))
    q = torch.zeros(len(one), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([q], lr=lr)
    for k in range(steps):
        P, m, d, ok = data[k % len(data)]
        p = (draw(g, torch.sigmoid(q), P, W, H, cfg) / d.clamp_min(EPS)).clamp(1e-4, 1 - 1e-4)
        loss = F.binary_cross_entropy(p[ok], m[ok])
        opt.zero_grad(); loss.backward(); opt.step()
    return q.detach(), torch.stack([x[3] for x in data]).float().mean().item()




def chamber(g, q, shape, cfg):
    """P(inside) on every voxel, from parallel planes along z."""
    X, Y, Z = shape
    one, s, out = torch.ones(len(q), device="cuda"), torch.sigmoid(q), np.zeros(shape, np.float32)
    P = np.eye(4)
    with torch.no_grad():
        for z in range(Z):
            P[2, 3] = z
            d = draw(g, one, P, X, Y, cfg)
            out[:, :, z] = torch.where(d > EPS, draw(g, s, P, X, Y, cfg) / d.clamp_min(EPS), 0).T.cpu().numpy()
    return out


def dice(a, b):
    return 2 * (a & b).sum() / max(1, a.sum() + b.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label_views", type=int, default=6)
    ap.add_argument("--key_frames", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--frames", type=int, nargs="*")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    M = np.load(Path(a.data) / "volumes.npz")["mask"]; shape = M.shape[1:]
    meta = json.load(open(Path(a.data) / "meta.json")); vox = meta["spacing_mm"] ** 3 / 1000
    W, H, poses = plane_poses(shape, "rotational", 180, 180)
    ids = np.round(np.linspace(0, 180, a.label_views, endpoint=False)).astype(int).tolist()
    frames = a.frames or list(range(len(M)))
    rows, pred, qkey, hold = [], {}, None, None
    for t in frames:
        g = {k: v.cuda() for k, v in torch.load(Path(a.model) / f"frame_{t:02d}.pt").items()}
        labels = {i: sample(M[t].astype(np.float32), poses[i], W, H, 1) > 0.5 for i in ids}
        q, cover = fit_q(g, labels, poses, W, H, cfg, a.steps)
        sb = shape_blend(labels, 180, shape, W)
        if t in a.key_frames:
            qkey, hold = q, sb
        res = dict(ours=chamber(g, q, shape, cfg) > 0.5, prop=chamber(g, qkey, shape, cfg) > 0.5, shape=sb, hold=hold)
        row = dict(frame=t, time_s=meta["time_s"][t], ref_ml=M[t].sum() * vox)
        for k, v in res.items():
            row[f"{k}_ml"], row[f"{k}_dice"] = v.sum() * vox, dice(v, M[t])
        rows.append(row); pred[t] = np.packbits(res["ours"])
        print(f">>> {t:2d} ref {row['ref_ml']:5.1f} ml | " + " | ".join(
            f"{k} {row[k + '_ml']:5.1f} ml dice {row[k + '_dice']:.3f}" for k in res), flush=True)
    stem = Path(a.model) / f"chamber_L{a.label_views}{a.tag}"
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows([{k: round(float(v), 4) for k, v in r.items()} for r in rows])
    np.savez_compressed(f"{stem}.npz", shape=np.array(shape), frames=np.array(frames), bits=np.stack([pred[t] for t in frames]))
    ef = lambda k: 100 * (1 - min(r[f"{k}_ml"] for r in rows) / max(r[f"{k}_ml"] for r in rows))
    print(f">>> EF: reference {ef('ref'):.1f}%")
    for k in ("ours", "prop", "shape", "hold"):
        err = np.mean([abs(r[f"{k}_ml"] - r["ref_ml"]) for r in rows])
        print(f">>> {k:5s} EF {ef(k):5.1f}% | mean Dice {np.mean([r[k + '_dice'] for r in rows]):.3f} | mean volume error {err:.1f} ml")


if __name__ == "__main__":
    main()
