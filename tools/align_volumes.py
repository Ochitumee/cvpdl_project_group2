"""Place one 3D recording in the space of another one of the same patient (probe moved in between): rigid search by
image correlation at several equal ECG phases. Writes {"R": 3x3, "t_mm": 3, "score"}: p_ref = R p_mov + t (mm, probe at 0).

  python tools/align_volumes.py <reference data folder> <moving data folder> <out.json> [--wide]
"""
import json, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

def load(d):
    D, m = np.load(d + "/volumes.npz"), json.load(open(d + "/meta.json")); return D["vol"], np.array(m["phase"]), m["spacing_mm"]
Vr, pr, sp = load(sys.argv[1]); Vm, pm, _ = load(sys.argv[2]); phases = (.1, .35, .6, .85); rng = np.random.default_rng(0)
pick = lambda V, p: [gaussian_filter(V[int(np.abs(p - q).argmin())].astype(np.float32), 2) for q in phases]
A, B = pick(Vr, pr), pick(Vm, pm); inA = [gaussian_filter((Vr[0] > 0).astype(np.float32), 1)][0]; inB = Vm.max(0) > 0
off = lambda V: np.array([(V.shape[1] - 1) / 2, 0, (V.shape[3] - 1) / 2]); oa, ob = off(Vr), off(Vm)
P = np.argwhere(inB); P = P[(P[:, 1] * sp > 18) & (P[:, 1] < .97 * Vr.shape[2])]; P = P[rng.choice(len(P), 14000, replace=False)]; Y = [b[tuple(P.T)] for b in B]; pm_ = (P - ob) * sp

def ncc(z):
    R = Rot.from_euler("yxz", [z[0], z[1], z[2]]).as_matrix(); q = ((pm_ @ R.T + np.array(z[3:]) * 10) / sp + oa).T
    ok = map_coordinates(inA, q, order=1) > .9
    if ok.mean() < .3: return -1.
    s = 0
    for a, y in zip(A, Y):
        u, v = map_coordinates(a, q[:, ok], order=1), y[ok]; u, v = u - u.mean(), v - v.mean(); s += (u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum())
    return s / len(A)
SH = [(0, 0, 0)] if "--wide" not in sys.argv else [(x, 0, z) for x in (-4, -2, 0, 2, 4) for z in (-3, 0, 3)]   # cm; --wide: the probe moved more
C = [(ncc((az, ti, ro, *sh)), az, ti, ro, *sh) for sh in SH for az in np.deg2rad(np.arange(0, 360, 12)) for ti in np.deg2rad([-25, 0, 25]) for ro in np.deg2rad([-25, 0, 25])]
C.sort(reverse=True); F = []
for c in C[:10]:
    o = minimize(lambda z: -ncc(z), list(c[1:]), method="Powell", options=dict(maxiter=8, xtol=.005, ftol=1e-4)); F.append((-o.fun, o.x))
F.sort(key=lambda x: -x[0])
for s, z in F[:6]: print("score", round(s, 3), "azimuth/tilt/roll", np.rad2deg(z[:3]).round(1), "shift mm", (z[3:] * 10).round(1))
s, z = F[0]; json.dump(dict(R=Rot.from_euler("yxz", z[:3]).as_matrix().tolist(), t_mm=(z[3:] * 10).tolist(), score=float(s)), open(sys.argv[3], "w"), indent=1)
