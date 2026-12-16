"""An atrium without any reference mesh: hand-traced outlines at two moments + timing from our tracked motion.

Outlines (docs/combined_<id>/<ra|la>_outlines.json): full ones in aligned 2D clips, side walls and roof in planes of its
ventricle's 3D recording (the bottom is often cut off there). One smooth surface is fitted per moment. The motion
field already learned by beat_4d.py on that ventricle's recording moves the smallest shape through the beat; its
relative volume gives the timing, and the shape is interpolated between the two outlined ones. Its roof then yields to our
ventricle in every frame, because the two share the valve and cannot overlap. Accuracy is unknown.

  .venv\\Scripts\\python.exe tools\\trace_atrium.py 2158f461 ra       writes output/4d_2158f461_ra and data/mp/2158f461_ra/meta.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull, Delaunay
from mesh_tools import grid_at, mesh_mask, mesh_volume, push_out, sdf
from render_mesh import smooth

pid, at = sys.argv[1:3]; ve = {"ra": "rv", "la": "lv"}[at]; doc, rv = Path(f"docs/combined_{pid}"), Path(f"output/4d_{pid}_{ve}"); L = json.load(open(doc / f"{at}_outlines.json"))
meta = json.load(open(f"data/mp/{pid}_{ve}/meta.json")); sp, shape, ph = meta["spacing_mm"], meta["shape"][1:], np.array(meta["phase"]); off = np.array([(shape[0] - 1) / 2, 0, (shape[2] - 1) / 2])
J = json.load(open(doc / "rv_to_lv.json")); Rr, tr = np.array(J["R"]), np.array(J["t_mm"]); R, t = (Rr, tr) if ve == "rv" else (np.eye(3), np.zeros(3))      # left ventricle recording = reference space

def clip_pose(name):
    az, ti, ro, *d = json.load(open(doc / f"align_{name}.json"))["p"]; ex, n, dn = np.array([np.cos(az), 0, np.sin(az)]), np.array([-np.sin(az), 0, np.cos(az)]), np.array([0, 1., 0]); d2 = dn * np.cos(ti) + n * np.sin(ti)
    o, u, v = np.array(d), ex * np.cos(ro) + d2 * np.sin(ro), d2 * np.cos(ro) - ex * np.sin(ro); return (Rr @ o + tr, Rr @ u, Rr @ v) if name.endswith("rv") else (o, u, v)

def dense(p, step=2.):
    p = np.array(p, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = np.arange(0, s[-1], step); return np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])

nt, nl = 41, 80; th, la = np.meshgrid(np.linspace(0, np.pi, nt), np.linspace(0, 2 * np.pi, nl, endpoint=False), indexing="ij"); dirs = np.stack([np.sin(th) * np.cos(la), np.cos(th), np.sin(th) * np.sin(la)], -1).reshape(-1, 3)
i, j = np.meshgrid(np.arange(nt - 1), np.arange(nl), indexing="ij"); q = lambda a, b: (a * nl + b % nl).ravel()
faces = np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1)], 1), np.stack([q(i, j), q(i + 1, j + 1), q(i, j + 1)], 1)])
ix = np.arange(nt * nl); ix[:nl] = 0; ix[-nl:] = (nt - 1) * nl; faces = ix[faces]; faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]   # one vertex per pole
used, faces = np.unique(faces, return_inverse=True); faces = faces.reshape(-1, 3); dirs = dirs[used]; X = []
for k in (0, 1):
    P = []
    for name, o in L["clips"].items(): (c, eu, ev), (u, v) = clip_pose(name), dense(o[k]); P.append(c + u[:, None] * eu + v[:, None] * ev)
    for a, o in L["planes"].items():
        for line in o[k]: u, v = dense(line); a_ = np.deg2rad(float(a)); P.append(np.stack([L["axis_xz"][0] + u * np.cos(a_), v, L["axis_xz"][1] + u * np.sin(a_)], 1))
    P = np.concatenate(P); c = (P.min(0) + P.max(0)) / 2
    if L.get("convex"): h = Delaunay(P); w = P[h.simplices]; vol_ = np.abs(np.linalg.det(w[:, 1:] - w[:, :1])); c = (w.mean(1) * vol_[:, None]).sum(0) / vol_.sum()
    r = np.linalg.norm(P - c, axis=1); d = (P - c) / r[:, None]
    f = RBFInterpolator(d, r, kernel="thin_plate_spline", smoothing=.6)
    if L.get("convex"): H = ConvexHull(P).equations; f = lambda x: 1 / ((x @ H[:, :3].T) / -(H[:, :3] @ c + H[:, 3])).max(1)     # thin chamber seen from few sides: convex hull of the outlines
    e = np.abs(f(d) - r); rad = f(dirs); X.append(c + rad[:, None] * dirs)
    print(("smallest", "fullest")[k], f"{mesh_volume(X[-1], faces) / 1000:.0f} ml; outlines to surface: mean {e.mean():.1f} mm, 95% within {np.percentile(e, 95):.1f} mm; radius {rad.min():.0f}-{rad.max():.0f} mm")
Y = [((x - t) @ R) / sp + off for x in X]; T = len(ph); v0 = torch.tensor(Y[0], dtype=torch.float32)      # voxels of the right ventricle recording
vol = np.array([mesh_volume(Y[0], faces)] + [mesh_volume((v0 + grid_at(torch.load(rv / f"field_00_to_{k:02d}.pt"), tuple(shape), v0)).numpy().astype(float), faces) for k in range(1, T)])
s = np.clip((vol - vol[0]) / (vol.max() - vol[0]), 0, 1); print("tracked volume", (vol * sp ** 3 / 1000).round(0)); print("phase", s.round(2), "fullest at frame", vol.argmax(), "ECG phase", ph[vol.argmax()].round(2))
out = Path(f"output/4d_{pid}_{at}"); out.mkdir(exist_ok=True); pts = [(1 - w) * Y[0] + w * Y[1] for w in s]; n, m = len(dirs), len(faces)
B = np.load(rv / "beat_mesh.npz"); o = B["offsets"]; before = [mesh_volume(p, faces) * sp ** 3 / 1000 for p in pts]
for k in range(T):
    f = B["faces"][o[k][1]:o[k + 1][1]]; vm = mesh_mask(smooth(B["points"][o[k][0]:o[k + 1][0]].astype(float), f), f, (shape[0], 200, shape[2]))
    p = smooth(pts[k], faces); c = p.mean(0); i, j = np.nonzero(vm.any(1)); near = np.hypot(i - c[0], j - c[2]) * sp < 14    # valve plane = ventricle floor above the atrium
    y = vm.shape[1] - 1 - vm[i[near], ::-1, j[near]].argmax(1); q_ = np.linalg.lstsq(np.stack([i[near], j[near], np.ones(near.sum())], 1), y, rcond=None)[0]
    p[:, 1] = np.maximum(p[:, 1], p[:, 0] * q_[0] + p[:, 2] * q_[1] + q_[2] + 1); pts[k] = push_out(p, sdf(vm), 1.)
print("volume change from yielding to the ventricle (ml)", np.round([mesh_volume(p, faces) * sp ** 3 / 1000 - b for p, b in zip(pts, before)], 1))
np.savez_compressed(out / "beat_mesh.npz", points=np.concatenate(pts).astype(np.float32), faces=np.tile(faces, (T, 1)), offsets=np.array([[k * n, k * m] for k in range(T + 1)]))
with open(out / "beat.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "time_s", "phase", "ours_ml"]); w.writerows([[k, round(meta["time_s"][k], 4), round(s[k], 4), round(mesh_volume(pts[k], faces) * sp ** 3 / 1000, 2)] for k in range(T)])
Path(f"data/mp/{pid}_{at}").mkdir(exist_ok=True); json.dump(dict(chamber=f"{at} (traced)", spacing_mm=sp, shape=[T, shape[0], 200, shape[2]], phase=ph.tolist(), time_s=meta["time_s"]), open(f"data/mp/{pid}_{at}/meta.json", "w"))
if at == "ra" and Path(f"output/4d_{pid}_la/beat.csv").exists():
    la_ = list(csv.DictReader(open(f"output/4d_{pid}_la/beat.csv"))); pl = np.array(json.load(open(f"data/mp/{pid}_la/meta.json"))["phase"]); key = "ref_ml" if "ref_ml" in la_[0] else "ours_ml"
    print("correlation with the left atrium's curve (" + key + ")", np.corrcoef(np.interp(ph, pl, np.array([float(x[key]) for x in la_])), s)[0, 1].round(2))
