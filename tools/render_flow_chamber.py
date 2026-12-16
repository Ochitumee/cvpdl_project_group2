"""Combined video: our beating 3D chamber with a color Doppler slice of the same patient inside it.

The two recordings were made separately: the slice is placed with a rigid pose found by matching the images
(align.json) and timed by ECG phase. Colors are the scanner's measured velocities (toward / away from the probe).
Flow is only drawn inside the ventricle, the rough atrium (rough_atrium.py, optional) and a hand-drawn outflow
region (<model>/outflow.json, slice mm); the rest is mostly noise and moving walls.

  .venv\\Scripts\\python.exe tools\\render_flow_chamber.py --data data/mp/de507c6c --model output/4d_de507c6c
"""
import argparse, csv, json
from pathlib import Path
import imageio.v2 as iio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.path import Path as Poly
from scipy.ndimage import binary_dilation, map_coordinates
from mesh_tools import mesh_mask
from render_mesh import smooth

BG, FG, OURS, REF = "#101418", "#e8eaed", "#ff6b5e", "#9aa5b1"
FLOW = LinearSegmentedColormap.from_list("flow", ["#7fe3ff", "#1f6dff", "#0a1a66", "#150a10", "#7a0f0f", "#ff3b1f", "#ffd34d"])

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--sub", type=int, default=3, help="video frames per heart frame"); ap.add_argument("--beats", type=int, default=4); ap.add_argument("--stills", type=int, nargs="*", help="only save these video frames as png"); a = ap.parse_args()
out = Path(a.model); meta = json.load(open(Path(a.data) / "meta.json")); sp = meta["spacing_mm"]; shape = meta["shape"][1:]; A = json.load(open(out / "align.json"))
B = np.load(out / "beat_mesh.npz"); o = B["offsets"]; T = len(o) - 1
rows = list(csv.DictReader(open(out / "beat.csv"))); ml, ref = (np.array([float(r[k]) for r in rows]) for k in ("ours_ml", "ref_ml"))
D = np.load(out / "doppler.npz"); ph3 = np.array(A["phase3d"]); c0 = np.array([shape[0] / 2, 0, shape[2] / 2]) * sp
az, ti, ro, *d = A["p"]; ex = np.array([np.cos(az), 0, np.sin(az)]); nn = np.array([-np.sin(az), 0, np.cos(az)]); dn = np.array([0, 1., 0])
d2 = dn * np.cos(ti) + nn * np.sin(ti); eu, ev = ex * np.cos(ro) + d2 * np.sin(ro), d2 * np.cos(ro) - ex * np.sin(ro)
place = lambda u, v: c0 + np.array(d) + u[..., None] * eu + v[..., None] * ev                # slice (mm) -> 3D (mm)
pol = lambda r, t: (r * np.sin(t), r * np.cos(t))

st = 2; r, t = D["r"], D["a"]; re, te = np.interp(np.arange(0, len(r) + 1, st) - .5, np.arange(len(r)), r), np.interp(np.arange(len(t) + 1) - .5, np.arange(len(t)), t)
gr = place(*pol(*np.meshgrid(re, te, indexing="ij"))); quad = np.stack([gr[:-1, :-1], gr[1:, :-1], gr[1:, 1:], gr[:-1, 1:]], 2).reshape(-1, 4, 3)
mid = quad.mean(1); n = len(re) - 1; vel = D["vel"][:, ::st][:, :n].reshape(len(D["vel"]), -1)
mesh, cut, inq, la, lacut, keep = [], [], [], [], [], []
L = np.load(out / "atrium.npz") if (out / "atrium.npz").exists() else None; of = out / "outflow.json"; flow_out = np.array(json.load(open(of))) if of.exists() else None
uu, vv = np.meshgrid(np.arange(-75, 76, .5), np.arange(0, 165, .5)); P = place(uu, vv) / sp
big = (shape[0], 215, shape[2]); um = (mid - c0 - np.array(d)) @ eu; vm = (mid - c0 - np.array(d)) @ ev
tube = Poly(flow_out).contains_points(np.stack([uu.ravel(), vv.ravel()], 1)).reshape(uu.shape) if flow_out is not None else np.zeros(uu.shape, bool)
for k in range(T):
    v, f = B["points"][o[k][0]:o[k + 1][0]].astype(float), B["faces"][o[k][1]:o[k + 1][1]]; m = mesh_mask(v, f, tuple(shape)).astype(np.float32)
    mesh.append((smooth(v, f) * sp, f)); cut.append(map_coordinates(m, P.transpose(2, 0, 1), order=1)); inq.append(map_coordinates(m, (mid / sp).T, order=1) > .5); region = (cut[-1] > .5) | tube
    if L is not None:
        la.append((L["points"][k], L["faces"])); lacut.append(map_coordinates(mesh_mask(L["points"][k] / sp, L["faces"], big).astype(np.float32), P.transpose(2, 0, 1), order=1)); region |= lacut[-1] > .5
    keep.append(binary_dilation(region, iterations=5))                             # 2.5 mm margin for wall motion and alignment
R, TH = np.hypot(uu, vv), np.arctan2(uu, vv); idx = lambda x, g: (x - g[0]) / (g[-1] - g[0]) * (len(g) - 1)
bm = [np.nan_to_num(map_coordinates(b.astype(float), [idx(R, D["br"]), idx(TH, D["ba"])], order=1, cval=np.nan)) for b in D["bmode"]]
cd = [map_coordinates(x, [idx(R, r), idx(TH, t)], order=0, cval=np.nan) for x in D["vel"]]
ny = float(D["nyquist"]); norm = Normalize(-ny, ny); center = mesh[0][0].mean(0); h = np.abs(mesh[0][0] - center).max(0); side0 = np.sign(nn @ nn) * nn

def view(yaw, el=.18):
    f = side0 * np.cos(yaw) + ex * np.sin(yaw); f = f * np.cos(el) - dn * np.sin(el); rt = np.cross(f, dn); rt /= np.linalg.norm(rt)
    return f, rt, np.cross(rt, f)                                      # toward viewer, right, up/down

plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "font.size": 13})
N = T * a.sub; w = None if a.stills else iio.get_writer(out / "flow_in_chamber.mp4", fps=24, quality=8, macro_block_size=8)
for i in (a.stills if a.stills else range(N * a.beats)):
    q = (i % N) / N; p = ph3[0] + q * (ph3[-1] - ph3[0]); k = int(np.abs(ph3 - p).argmin()); j = int(np.abs(D["phase"] - p).argmin())
    fig = plt.figure(figsize=(16, 8), dpi=80, facecolor=BG)
    fig.text(.015, .945, "One patient: our beating 4D heart + measured blood flow", fontsize=21, fontweight="bold")
    ax = fig.add_axes([.01, .085, .33, .78]); ax.set_title("2D color Doppler (real measurement)\nyellow: main pump, our model" + ("   green: left atrium, rough" if la else ""), fontsize=13)
    ext = [-75, 75, 165, 0]; ax.imshow(bm[j], cmap="gray", vmin=0, vmax=200, extent=ext); ax.imshow(np.ma.masked_where(~np.isfinite(cd[j]) | ~keep[k], cd[j]), cmap=FLOW, norm=norm, extent=ext, alpha=.62, interpolation="nearest")
    ax.contour(uu, vv, cut[k], [.5], colors="#ffd400", linewidths=2); ax.axis("off")
    if la: ax.contour(uu, vv, lacut[k], [.5], colors="#7dffb0", linewidths=2, linestyles="--")
    ax = fig.add_axes([.34, .02, .42, .88], facecolor=BG); ax.axis("off"); ax.set_title("Both together in 3D", fontsize=15)
    f, rt, up = view(np.deg2rad(38) * np.sin(2 * np.pi * i / (N * a.beats)));
    if (up @ dn) > 0: up = -up
    if (rt @ ex) < 0: rt = -rt
    pr = lambda x: np.stack([(x - center) @ rt, (x - center) @ up], -1)
    v, fc = mesh[k]; tri = v[fc]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    if ((tri.mean(1) - v.mean(0)) * nrm).sum() < 0: nrm = -nrm
    facing = nrm @ f; light = f * .7 + up * .6 + rt * .3; light /= np.linalg.norm(light); sh = np.clip(np.abs(nrm @ light), 0, 1)
    base = np.array([.93, .62, .55]); rim = (1 - np.abs(facing)) ** 2
    def wall(tri, sel, sh, rim, base, al, z, glow=.45):
        c = np.concatenate([np.clip(base * (.3 + .7 * sh[sel])[:, None], 0, 1), (al + glow * rim[sel])[:, None].clip(0, 1)], 1); ax.add_collection(PolyCollection(pr(tri[sel]), facecolors=c, edgecolors="none", zorder=z))
    if la:
        lt = la[k][0][la[k][1]]; ln = np.cross(lt[:, 1] - lt[:, 0], lt[:, 2] - lt[:, 0]); ln /= np.linalg.norm(ln, axis=1, keepdims=True) + 1e-9
        if ((lt.mean(1) - la[k][0].mean(0)) * ln).sum() < 0: ln = -ln
        lf = ln @ f; ls = np.abs(ln @ light); lr = (1 - np.abs(lf)) ** 2; teal = np.array([.45, .85, .68]); wall(lt, lf <= 0, ls, lr, teal, .26, 1, .25)
    wall(tri, facing <= 0, sh, rim, base, .42, 1); s = vel[j]; near = keep[k][np.clip((vm / .5).round().astype(int), 0, uu.shape[0] - 1), np.clip(((um + 75) / .5).round().astype(int), 0, uu.shape[1] - 1)]
    ok = np.isfinite(s) & (np.abs(s) > .06) & near; c = FLOW(norm(s[ok])); c[:, 3] = np.where(inq[k][ok], .97, .8)
    ax.add_collection(PolyCollection(pr(quad[ok]), facecolors=c, edgecolors="none", zorder=2)); wall(tri, facing > 0, sh, rim, base, .07, 3)
    if la: wall(lt, lf > 0, ls, lr, teal, .05, 3, .25)
    ax.set_xlim(-72, 72); ax.set_ylim(-108, 60); ax.set_aspect("equal")
    def tag(p3, xy, text, col): ax.annotate(text, pr(p3[None])[0], xy, color=col, fontsize=13, ha="center", va="center", fontweight="bold", arrowprops=dict(arrowstyle="-", color=col, lw=1.3), zorder=9)
    tag(v.mean(0) - dn * 38, (-52, 48), "Left ventricle\n(main pump)", "#ffb3a6")
    if la: tag(la[k][0].mean(0), (-52, -62), "Left atrium\n(fills the pump)\nrough, not tested", "#8df0bd")
    if flow_out is not None: tag(place(*flow_out.mean(0)), (59, -66), "Towards the aorta\n(blood goes out)", "#8cc4ff")
    cax = fig.add_axes([.45, .085, .20, .018]); cb = fig.colorbar(plt.cm.ScalarMappable(norm, FLOW), cax=cax, orientation="horizontal"); cb.set_label("away from probe   |   toward probe   (m/s)"); cb.outline.set_visible(False)
    ax = fig.add_axes([.80, .24, .18, .50], facecolor=BG); x = ph3 * float(D["rr"]); ax.plot(x, ref, "--", color=REF, lw=2, label="Scanner software"); ax.plot(x, ml, color=OURS, lw=2.6, label="Ours"); ax.plot(x[k], ml[k], "o", ms=13, color=OURS)
    ax.set_ylim(0, ml.max() * 1.35); ax.set_title(f"{ml[k]:.0f} ml in the chamber", fontsize=15); ax.set_xlabel("time (s)"); ax.legend(frameon=False, fontsize=11, loc="upper right"); ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color(REF)
    up_ = k < ml.argmin(); fig.text(.89, .14, "Squeezing: blood goes out" if up_ else "Filling: blood comes in", ha="center", fontsize=15, color="#6fb4ff" if up_ else "#ff8a5c", fontweight="bold")
    fig.text(.015, .015, "Two separate recordings, aligned by image matching and ECG.\nVery fast flow can flip color. Data: EchoXFlow (CC BY-NC-SA 4.0).", fontsize=11, color=REF)
    fig.canvas.draw(); im = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    if a.stills: iio.imwrite(out / f"flow_still_{k:02d}.png", im)
    else: w.append_data(im)
    plt.close(fig)
if w: w.close(); print(out / "flow_in_chamber.mp4", N * a.beats, "frames")
