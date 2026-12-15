"""Final 4D video: real slice | our Gaussians' slice | 3D beating chamber | blood-volume curve.

The slice shown was never used for training. The chamber comes from beat_4d.py (outlined slices in
two frames only); its color is how far the wall has moved inward from the fullest moment.

  .\\run_bigus.bat tools\\render_beat_video.py --data data/echo4d_8d864b48 --model output/4d_full --ed 0 --es 11
"""
import argparse, csv, json, sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))

import imageio.v2 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.sparse import coo_matrix
from scipy.ndimage import distance_transform_edt as edt, map_coordinates

from arguments import GeneralParams
from utils.gaussian_model import GaussianModel
from utils.renderer import Renderer
from utils.slice import Slice
from mesh_tools import mesh_mask
from tee_to_bigus import plane_poses, sample

BG, FG, OURS, REF = "#101418", "#e8eaed", "#ff6b5e", "#9aa5b1"


def smooth(v, f, n=12):
    """Taubin smoothing: removes voxel ridges without shrinking. Display only, not used for numbers."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).clip(1)
    for _ in range(n):
        for lam in (.6, -.63):
            v = v + lam * (A @ v / deg - v)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--ed", type=int, required=True); ap.add_argument("--es", type=int, required=True)
    ap.add_argument("--angle", type=int, default=2, help="held-out slice to show (degrees, not a multiple of 5)")
    ap.add_argument("--title", default="", help="headline; write _ for a space")
    ap.add_argument("--beats", type=int, default=6); ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.model)
    V = np.load(Path(a.data) / "volumes.npz")["vol"].astype(np.float32); T, shape = len(V), V.shape[1:]
    sp = json.load(open(Path(a.data) / "meta.json"))["spacing_mm"]
    rows = list(csv.DictReader(open(out / "beat.csv"))); col = lambda k: np.array([float(r[k]) for r in rows])
    ts, ours, ref = col("time_s"), col("ours_ml"), col("ref_ml")
    B = np.load(out / "beat_mesh.npz"); o = B["offsets"]
    mesh = [(B["points"][o[t][0]:o[t + 1][0]], B["faces"][o[t][1]:o[t + 1][1]]) for t in range(T)]

    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    W, H, poses = plane_poses(shape, "rotational", 180, 180); P = poses[a.angle]
    mask = torch.from_numpy(np.mean([sample(V[0], poses[i], W, H, 1) > 0 for i in range(0, 180, 5)], 0) >= .05)
    rend = Renderer(cfg, mask); rend.GM = GaussianModel(cfg)
    real, model, line = [], [], []
    inside = [mesh_mask(v.astype(float), f, shape) for v, f in mesh]
    for t in range(T):
        d = torch.load(out / f"frame_{t:02d}.pt")
        for k in ("xyz", "quaternion", "scale", "reflectivity", "c_scale"):
            setattr(rend.GM, f"_{k}", d[k].cuda())
        im = np.clip(sample(V[t], P, W, H, 1) / 255, 0, 1).astype(np.float32)
        with torch.no_grad():
            model.append(rend.render(Slice(0, torch.from_numpy(im), torch.tensor(P, dtype=torch.float32)))[0].cpu().numpy())
        real.append(im); line.append(sample(inside[t].astype(np.float32), P, W, H, 1))

    depth = edt(inside[a.ed]) * sp                                   # mm inside the fullest shape
    tri, shade, move = [], [], []
    light = np.array([.45, -.75, .5]); light /= np.linalg.norm(light)
    for v, f in mesh:
        v = smooth(v.astype(float), f)
        p = v[:, [0, 2, 1]] * sp * [1, 1, -1]; q = p[f]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        vn = np.zeros_like(p); [np.add.at(vn, f[:, i], n) for i in range(3)]
        n = vn[f].mean(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        if ((p[f].mean(1) - p.mean(0)) * n).sum() < 0:
            n = -n
        tri.append(q); shade.append(n); move.append(map_coordinates(depth, v[f].mean(1).T, order=1, mode="nearest"))
    vmax = float(np.ceil(np.percentile(move[a.es], 98))); cmap = plt.get_cmap("plasma")
    c = tri[a.ed].reshape(-1, 3).mean(0); hh = np.abs(tri[a.ed].reshape(-1, 3) - c).max(0)

    plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "font.size": 12})
    w = iio.get_writer(out / "beating_heart.mp4", fps=a.fps, quality=8, macro_block_size=8)
    n_fr = T * a.beats
    for k in range(n_fr):
        t = k % T; fig = plt.figure(figsize=(16, 7.2), dpi=80, facecolor=BG)
        fig.text(.012, .945, a.title.replace("_", " "), fontsize=19, fontweight="bold")
        for x, im, name in ((.01, real[t], "Real ultrasound\n(slice hidden from the model)"), (.225, model[t], "Our 4D Gaussian model\n(same slice, predicted)")):
            ax = fig.add_axes([x, .04, .205, .80]); ax.imshow(im, cmap="gray", vmin=0, vmax=.75); ax.axis("off")
            ax.set_title(name, fontsize=13)
        ax.contour(line[t], [.5], colors=OURS, linewidths=1.8)
        ax = fig.add_axes([.43, .02, .30, .88], projection="3d", facecolor=BG, computed_zorder=False)
        az = 360 * k / n_fr; e, r = np.deg2rad(12), np.deg2rad(az)
        view = np.array([np.cos(e) * np.cos(r), np.cos(e) * np.sin(r), np.sin(e)])
        side = np.array([-np.sin(r), np.cos(r), 0]); L = view * .75 + side * .45 + np.array([0, 0, .5]); L /= np.linalg.norm(L)
        s = np.clip(shade[t] @ L, 0, 1); rgb = cmap(np.clip(move[t] / vmax, 0, 1))[:, :3] * (.35 + .65 * s)[:, None]
        rgb = np.clip(rgb + .25 * (s ** 20)[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(tri[t], facecolors=rgb, edgecolors=rgb, linewidths=.3))
        R = max(hh[0], hh[1]) * 1.02
        ax.set_xlim(c[0] - R, c[0] + R); ax.set_ylim(c[1] - R, c[1] + R); ax.set_zlim(c[2] - hh[2], c[2] + hh[2])
        ax.set_box_aspect((R, R, hh[2]), zoom=1.25); ax.view_init(12, az); ax.axis("off")
        fig.text(.58, .885, "Left ventricle, the heart's main pump (3D)", ha="center", fontsize=13)
        cax = fig.add_axes([.50, .07, .16, .018]); cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), cmap), cax=cax, orientation="horizontal")
        cb.set_label("wall moved inward (mm)", fontsize=11); cb.outline.set_visible(False)
        ax = fig.add_axes([.79, .20, .19, .60], facecolor=BG)
        ax.plot(ts, ref, color=REF, ls="--", lw=2, label="Reference (scanner software)"); ax.plot(ts, ours, color=OURS, lw=2.5, label="Ours")
        ax.plot(ts[[a.ed, a.es]], ours[[a.ed, a.es]], "s", ms=9, mfc="none", mec=FG, label="Outlined frames"); ax.plot(ts[t], ours[t], "o", color=OURS, ms=13)
        ax.set_ylim(0, ours.max() * 1.45); ax.set_xlabel("time (s)"); ax.set_ylabel("blood in chamber (ml)"); ax.legend(frameon=False, fontsize=10, loc="upper left")
        ax.set_title(f"{ours[t]:.0f} ml now", fontsize=15)
        ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(REF)
        fig.text(.885, .07, f"Pumps out {100 * (1 - ours.min() / ours.max()):.0f}% per beat", ha="center", fontsize=13)
        fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        if k in (a.ed + T, a.es + T):
            fig.savefig(out / f"still_{'ED' if t == a.ed else 'ES'}.png", facecolor=BG)
        plt.close(fig)
    w.close(); print(f">>> {out / 'beating_heart.mp4'}: {n_fr} frames")


if __name__ == "__main__":
    main()
