"""Several beating hearts side by side: same size scale, same clock, same color scale.

Uses the results of beat_4d.py (no GPU). Each item is  name|data folder|model folder|label
  .venv\\Scripts\\python.exe tools\\render_compare.py --out out.mp4 "a|data/mp/a|output/4d_a|Weak heart" ...
"""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imageio.v2 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import distance_transform_edt as edt, map_coordinates
from scipy.sparse import coo_matrix

from mesh_tools import mesh_mask

BG, FG, OURS, REF = "#101418", "#e8eaed", "#ff6b5e", "#9aa5b1"


def smooth(v, f, n=12):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr(); deg = np.asarray(A.sum(1)).clip(1)
    for _ in range(n):
        for lam in (.6, -.63):
            v = v + lam * (A @ v / deg - v)
    return v


def load(item):
    name, data, model, label = item.split("|")
    m = json.load(open(Path(data) / "meta.json")); sp = m["spacing_mm"]
    r = list(csv.DictReader(open(Path(model) / "beat.csv"))); g = lambda k: np.array([float(x[k]) for x in r])
    B = np.load(Path(model) / "beat_mesh.npz"); o = B["offsets"]; T = len(r); h = dict(label=label, t=g("time_s"), ml=g("ours_ml"), ref=g("ref_ml"), tri=[], n=[], mv=[])
    for t in range(T):
        v, f = B["points"][o[t][0]:o[t + 1][0]].astype(float), B["faces"][o[t][1]:o[t + 1][1]]
        if t == 0:
            depth = edt(mesh_mask(v, f, m["shape"][1:])) * sp
        v = smooth(v, f); p = v[:, [0, 2, 1]] * sp * [1, 1, -1]; q = p[f]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); vn = np.zeros_like(p)
        for i in range(3): np.add.at(vn, f[:, i], n)
        n = vn[f].mean(1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        n = n if ((q.mean(1) - p.mean(0)) * n).sum() > 0 else -n
        h["tri"].append(q); h["n"].append(n); h["mv"].append(map_coordinates(depth, v[f].mean(1).T, order=1, mode="nearest"))
    a = h["tri"][0].reshape(-1, 3); h["c"] = (a.max(0) + a.min(0)) / 2; h["half"] = np.ptp(a, axis=0) / 2
    h["period"] = h["t"][-1] + h["t"][1]
    return h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=4, help="heart time shown"); ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--slow", type=float, default=2, help="slow motion factor")
    a = ap.parse_args(); H = [load(i) for i in a.items]; n = len(H)
    R = max(h["half"][:2].max() for h in H) * 1.02; Z = max(h["half"][2] for h in H) * 1.02
    top = max(h["ml"].max() for h in H) * 1.12; vmax = 12; cmap = plt.get_cmap("plasma")
    plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "font.size": 11})
    N = int(a.seconds * a.slow * a.fps); w = iio.get_writer(a.out, fps=a.fps, quality=8, macro_block_size=8)
    fig = plt.figure(figsize=(3.6 * n, 8), dpi=80, facecolor=BG)
    for k in range(N):
        fig.clf(); now = k / a.fps / a.slow; az = 360 * k / N
        fig.text(.5, .955, "Different hearts, same size scale, same clock", ha="center", fontsize=18, fontweight="bold")
        fig.text(.5, .012, f"Brighter color = wall moved further inward (yellow = {vmax} mm or more). Shown {a.slow:g}x slower than real time.", ha="center", fontsize=11, color=REF)
        e, r = np.deg2rad(12), np.deg2rad(az); view = np.array([np.cos(e) * np.cos(r), np.cos(e) * np.sin(r), np.sin(e)])
        L = view * .75 + np.array([-np.sin(r), np.cos(r), 0]) * .45 + np.array([0, 0, .5]); L /= np.linalg.norm(L)
        for i, h in enumerate(H):
            T = len(h["t"]); x = now % h["period"]; t = int(np.argmin(np.abs(h["t"] - x)))
            if h["period"] - x < abs(h["t"][t] - x): t = 0
            ax = fig.add_axes([i / n, .33, 1 / n, .53], projection="3d", facecolor=BG, computed_zorder=False)
            s = np.clip(h["n"][t] @ L, 0, 1); rgb = np.clip(cmap(np.clip(h["mv"][t] / vmax, 0, 1))[:, :3] * (.35 + .65 * s)[:, None] + .25 * (s ** 20)[:, None], 0, 1)
            ax.add_collection3d(Poly3DCollection(h["tri"][t], facecolors=rgb, edgecolors=rgb, linewidths=.3)); c = h["c"]
            ax.set_xlim(c[0] - R, c[0] + R); ax.set_ylim(c[1] - R, c[1] + R); ax.set_zlim(c[2] - Z, c[2] + Z)
            ax.set_box_aspect((R, R, Z), zoom=1.3); ax.view_init(12, az); ax.axis("off")
            fig.text((i + .5) / n, .895, h["label"], ha="center", fontsize=15, fontweight="bold")
            ax = fig.add_axes([(i + .21) / n, .10, .72 / n, .18], facecolor=BG)
            ax.plot(h["t"], h["ref"], "--", color=REF, lw=1.5, label="Reference"); ax.plot(h["t"], h["ml"], color=OURS, lw=2.2, label="Ours"); ax.plot(h["t"][t], h["ml"][t], "o", color=OURS, ms=9)
            ax.set_ylim(0, top); ax.set_xlim(0, max(q["t"][-1] for q in H)); ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(REF); ax.set_xlabel("time (s)")
            if i == 0: ax.set_ylabel("blood (ml)"); ax.legend(frameon=False, fontsize=8, loc="lower left")
            fig.text((i + .5) / n, .305, f"pumps {h['ml'].max() - h['ml'].min():.0f} ml ({100 * (1 - h['ml'].min() / h['ml'].max()):.0f}%), {60 / h['period']:.0f} beats/min", ha="center", fontsize=12)
        fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        if k == int(.33 * a.slow * a.fps): fig.savefig(str(Path(a.out).with_suffix(".png")), facecolor=BG)
    w.close(); print(f">>> {a.out}: {N} frames")


if __name__ == "__main__":
    main()
