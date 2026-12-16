"""Rough left atrium from hand-traced outlines in three aligned 2D views at two moments. Display only, not validated.

Outlines: <model>/la_outlines.json {view: [[smallest (u, v) mm], [fullest (u, v) mm]]}; poses: <model>/al_<view>/align.json.
Each shape is a smooth surface (radius as a function of direction from its center) through the three outlines.
In between, the size follows our ventricle curve: the atrium is fullest when the ventricle is most squeezed (an assumption).
"""
import csv, json, sys
import numpy as np
from scipy.interpolate import RBFInterpolator

out, shape, sp = sys.argv[1], (163, 163, 163), .8
if len(sys.argv) > 2: m = json.load(open(sys.argv[2] + "/meta.json")); shape, sp = m["shape"][1:], m["spacing_mm"]

def pose(p):
    az, ti, ro, *d = p; ex, n, dn = np.array([np.cos(az), 0, np.sin(az)]), np.array([-np.sin(az), 0, np.cos(az)]), np.array([0, 1., 0])
    d2 = dn * np.cos(ti) + n * np.sin(ti); return np.array([shape[0] / 2, 0, shape[2] / 2]) * sp + d, ex * np.cos(ro) + d2 * np.sin(ro), d2 * np.cos(ro) - ex * np.sin(ro)

L = json.load(open(out + "/la_outlines.json")); nt, nl = 41, 80
th, la = np.meshgrid(np.linspace(0, np.pi, nt), np.linspace(0, 2 * np.pi, nl, endpoint=False), indexing="ij")
dirs = np.stack([np.sin(th) * np.cos(la), np.cos(th), np.sin(th) * np.sin(la)], -1).reshape(-1, 3); S = []
i, j = np.meshgrid(np.arange(nt - 1), np.arange(nl), indexing="ij"); q = lambda a, b: (a * nl + b % nl).ravel()
faces = np.concatenate([np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1)], 1), np.stack([q(i, j), q(i + 1, j + 1), q(i, j + 1)], 1)])
for k in (0, 1):
    C = []
    for view, o in L.items():
        c, eu, ev = pose(json.load(open(f"{out}/al_{view}/align.json"))["p"]); p = np.array(o[k] + o[k][:1], float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], 50, endpoint=False); C.append(c + np.interp(t, s, p[:, 0])[:, None] * eu + np.interp(t, s, p[:, 1])[:, None] * ev)
    P = np.concatenate(C); o3 = np.mean([c.mean(0) for c in C], 0); r = np.linalg.norm(P - o3, axis=1)
    f = RBFInterpolator((P - o3) / r[:, None], r, kernel="thin_plate_spline", smoothing=.02); S.append(o3 + f(dirs)[:, None] * dirs)
    a, b, c = (S[-1][faces[:, n]] for n in range(3)); vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6000
    print(("smallest", "fullest")[k], f"{vol:.0f} ml; outlines to surface {np.abs(r - f((P - o3) / r[:, None])).mean():.1f} mm on average; radius {f(dirs).min():.0f}-{f(dirs).max():.0f} mm")
w = np.array([float(x["phase"]) for x in csv.DictReader(open(out + "/beat.csv"))])
np.savez_compressed(out + "/atrium.npz", points=np.stack([(1 - x) * S[0] + x * S[1] for x in w]), faces=faces)
