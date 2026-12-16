"""Several beating chambers of one patient in one space, with measured color Doppler slices inside them.

Every chamber comes from its own 3D recording (beat_4d.py output), placed with align_volumes.py; Doppler slices are placed
with align_doppler.py. Everything is synchronized by ECG phase. Flow is drawn only inside the modelled chambers.

  .venv\\Scripts\\python.exe tools\\render_heart.py output/2158f461/scene.json output/2158f461/beating_heart_flow.mp4 [--stills 0.2 0.6]
"""
import argparse, csv, json
import imageio.v2 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from scipy.ndimage import binary_dilation, map_coordinates
from mesh_tools import mesh_mask
from render_mesh import smooth
from matplotlib.colors import LinearSegmentedColormap

BG, FG, REF = "#101418", "#e8eaed", "#9aa5b1"
FLOW = LinearSegmentedColormap.from_list("flow", ["#7fe3ff", "#1f6dff", "#0a1a66", "#150a10", "#7a0f0f", "#ff3b1f", "#ffd34d"])
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=48, help="video frames per heartbeat")
ap.add_argument("--beats", type=int, default=4); ap.add_argument("--stills", type=float, nargs="*"); a = ap.parse_args(); S = json.load(open(a.scene))

for c in S["chambers"]:
    m = json.load(open(c["data"] + "/meta.json")); B = np.load(c["model"] + "/beat_mesh.npz"); o = B["offsets"]; c["sp"], c["shape"], c["ph"] = m["spacing_mm"], m["shape"][1:], np.array(m["phase"])
    c["off"] = np.array([(c["shape"][0] - 1) / 2, 0, (c["shape"][2] - 1) / 2]); J = json.load(open(c["to_ref"])) if "to_ref" in c else dict(R=np.eye(3), t_mm=[0, 0, 0]); c["R"], c["t"] = np.array(J["R"]), np.array(J["t_mm"])
    c["mesh"], c["mask"] = [], []
    for k in range(len(o) - 1):
        v, f = B["points"][o[k][0]:o[k + 1][0]].astype(float), B["faces"][o[k][1]:o[k + 1][1]]
        c["mesh"].append((((smooth(v, f) - c["off"]) * c["sp"]) @ c["R"].T + c["t"], f)); c["mask"].append(mesh_mask(v, f, tuple(c["shape"])).astype(np.float32))
    r = list(csv.DictReader(open(c["model"] + "/beat.csv"))); c["ml"], c["ref"] = (np.array([float(x[k]) for x in r]) if k in r[0] else None for k in ("ours_ml", "ref_ml"))
near = lambda g, p: int(np.abs(g - p).argmin())
uu, vv = np.meshgrid(np.arange(-75, 76, .75), np.arange(0, 165, .75)); polar = lambda g, x: (x - g[0]) / (g[-1] - g[0]) * (len(g) - 1)
for w in S["flows"]:
    D = np.load(w["doppler"]); w["ph"], w["ny"] = D["phase"], float(D["nyquist"]); az, ti, ro, *d = json.load(open(w["pose"]))["p"]
    ex, nn, dn = np.array([np.cos(az), 0, np.sin(az)]), np.array([-np.sin(az), 0, np.cos(az)]), np.array([0, 1., 0]); d2 = dn * np.cos(ti) + nn * np.sin(ti)
    C = S["chambers"][w["in"]]; eu, ev = C["R"] @ (ex * np.cos(ro) + d2 * np.sin(ro)), C["R"] @ (d2 * np.cos(ro) - ex * np.sin(ro)); org = C["R"] @ np.array(d) + C["t"]
    w["place"] = lambda u, v, org=org, eu=eu, ev=ev: org + u[..., None] * eu + v[..., None] * ev; P = w["place"](uu, vv)
    w["cut"] = [[map_coordinates(M, (((P - c["t"]) @ c["R"]) / c["sp"] + c["off"]).transpose(2, 0, 1), order=1) for M in c["mask"]] for c in S["chambers"]]
    R, T = np.hypot(uu, vv), np.arctan2(uu, vv); w["bm"] = [np.nan_to_num(map_coordinates(b.astype(float), [polar(D["br"], R), polar(D["ba"], T)], order=1, cval=np.nan)) for b in D["bmode"]]
    w["cd"] = [map_coordinates(x, [polar(D["r"], R), polar(D["a"], T)], order=0, cval=np.nan) for x in D["vel"]]
    e = np.arange(0, uu.shape[1] - 1); f = np.arange(0, uu.shape[0] - 1); i, j = np.meshgrid(f, e, indexing="ij"); w["ij"] = (i.ravel(), j.ravel())
    q = lambda di, dj: w["place"](uu[0, 0] + (j + dj) * .75, vv[0, 0] + (i + di) * .75); w["quad"] = np.stack([q(0, 0), q(1, 0), q(1, 1), q(0, 1)], 2).reshape(-1, 4, 3)

center = np.mean([np.concatenate([c["mesh"][0][0] for c in S["chambers"]]).max(0), np.concatenate([c["mesh"][0][0] for c in S["chambers"]]).min(0)], 0); down = np.array([0, 1., 0])
norm = Normalize(-S["flows"][0]["ny"], S["flows"][0]["ny"]); plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "font.size": 12})
lo, hi = max(c["ph"][0] for c in S["chambers"]), min(c["ph"][-1] for c in S["chambers"])

def draw(p, yaw):
    f = np.array([np.sin(yaw), 0, np.cos(yaw)]) * np.cos(.15) - down * np.sin(.15); rt = np.cross(-down, f); rt /= np.linalg.norm(rt); up = np.cross(f, rt); pr = lambda x: np.stack([(x - center) @ rt, (x - center) @ up], -1)
    light = f * .7 + up * .6 + rt * .3; light /= np.linalg.norm(light); fig = plt.figure(figsize=(16, 9), dpi=80, facecolor=BG)
    fig.text(.015, .95, S["title"], fontsize=21, fontweight="bold"); K = [near(c["ph"], p) for c in S["chambers"]]
    ax3 = fig.add_axes([.235, .09, .52, .84], facecolor=BG); ax3.axis("off"); rank = np.argsort(np.argsort([c["mesh"][k][0].mean(0) @ f for c, k in zip(S["chambers"], K)]))   # 0 = farthest from the viewer
    for n, (c, k) in enumerate(zip(S["chambers"], K)):
        v, fc = c["mesh"][k]; tri = v[fc]; N = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        if ((tri.mean(1) - v.mean(0)) * N).sum() < 0: N = -N
        fa = N @ f; sh, rim = np.abs(N @ light), (1 - np.abs(fa)) ** 2
        for sel, al, z in ((fa <= 0, .34, 1 + .1 * rank[n]), (fa > 0, .13, 4 + .1 * rank[n])):
            col = np.concatenate([np.clip(np.array(c["color"]) * (.3 + .7 * sh[sel])[:, None], 0, 1), (al + .42 * rim[sel])[:, None].clip(0, 1)], 1); ax3.add_collection(PolyCollection(pr(tri[sel]), facecolors=col, edgecolors="none", zorder=z))
    for n, w in enumerate(S["flows"]):
        i = near(w["ph"], p); keep = np.zeros(uu.shape, bool)
        for s in w["show"]: keep |= w["cut"][s][K[s]] > .5
        s = np.where(keep, w["cd"][i], np.nan)[w["ij"]]; ok = np.isfinite(s) & (np.abs(s) > .06); ax3.add_collection(PolyCollection(pr(w["quad"][ok]), facecolors=FLOW(norm(s[ok])), edgecolors="face", linewidths=.2, zorder=2 + n))
        ax = fig.add_axes([.005, .49 - .435 * n, .235, .40]); ext = [-75, 75, 165, 0]; ax.imshow(w["bm"][i], cmap="gray", vmin=0, vmax=190, extent=ext); wide = binary_dilation(keep, iterations=3)
        ax.imshow(np.ma.masked_where(~np.isfinite(w["cd"][i]) | ~wide, w["cd"][i]), cmap=FLOW, norm=norm, extent=ext, alpha=.7, interpolation="nearest"); ax.axis("off"); ax.set_title(f"{w['title']}: 2D color Doppler", fontsize=12.5)
        for s in w["show"]:
            if (w["cut"][s][K[s]] > .5).any(): ax.contour(uu, vv, w["cut"][s][K[s]], [.5], colors=[S["chambers"][s]["color"]], linewidths=2)
    ax3.set_xlim(-88, 88); ax3.set_ylim(-84, 76); ax3.set_aspect("equal")
    for n, (c, k) in enumerate(zip(S["chambers"], K)):
        m = pr(c["mesh"][k][0].mean(0)[None])[0]; x, y = c["label"]
        ax3.annotate(f"{c['name']}\n({c['note']})" + (f"\n{c['sub']}" if "sub" in c else ""), m + (np.array([x, y]) - m) * .25, (x, y), color=np.clip(np.array(c["color"]) * 1.12, 0, 1), fontsize=13, ha="center", va="center", fontweight="bold", arrowprops=dict(arrowstyle="-", color=c["color"], lw=1.2), zorder=9)
        ax = fig.add_axes([.80, .765 - .205 * n, .18, .135], facecolor=BG)
        if c["ref"] is not None: ax.plot(c["ph"], c["ref"], "--", color=REF, lw=1.8, label="Scanner software")
        ax.plot(c["ph"], c["ml"], color=c["color"], lw=2.6, label="Ours"); ax.plot(c["ph"][k], c["ml"][k], "o", ms=11, color=c["color"])
        ax.set_ylim(0, S.get("volume_axis_ml", 130)); ax.set_xlim(0, 1); ax.set_title(f"{c['name']}: {c['ml'][k]:.0f} ml" + (" (by hand)" if c["ref"] is None else ""), fontsize=13); ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(REF); ax.set_xticks([0, .5, 1], ["", "", ""] if n < len(S["chambers"]) - 1 else ["0", "one heartbeat", "1"])
        if n == 0: ax.legend(frameon=False, fontsize=9.5, loc="lower left", ncol=2, columnspacing=1)
    cax = fig.add_axes([.40, .105, .19, .016]); cb = fig.colorbar(plt.cm.ScalarMappable(norm, FLOW), cax=cax, orientation="horizontal"); cb.set_label("blood moving away from probe   |   toward probe   (m/s)", fontsize=11); cb.outline.set_visible(False)
    lv = S["chambers"][1]; sq = K[1] < lv["ml"].argmin(); fig.text(.89, .045, "Ventricles squeeze" if sq else "Ventricles fill", ha="center", fontsize=15, fontweight="bold", color="#6fb4ff" if sq else "#ff8a5c")
    fig.text(.015, .012, "Separate recordings of one patient, aligned by image matching and ECG.   Very fast flow can flip color. Data: EchoXFlow (CC BY-NC-SA 4.0).", fontsize=10, color=REF)
    fig.canvas.draw(); im = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig); return im

if a.stills: [iio.imwrite(a.out.replace(".mp4", f"_{int(100 * p):02d}.png"), draw(p, y)) for p, y in zip(a.stills, (0, .5, -.5, 0))]
else:
    w = iio.get_writer(a.out, fps=24, quality=8, macro_block_size=8); N = a.steps * a.beats
    for i in range(N): w.append_data(draw(lo + (hi - lo) * (i % a.steps) / a.steps, np.deg2rad(40) * np.sin(2 * np.pi * i / N)))
    w.close(); print(a.out, N, "frames")
