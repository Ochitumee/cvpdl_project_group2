"""Shape overlap (3D Dice) with the reference on frames that were not outlined, 21 test patients, locked settings.

Descriptive only, no tuning. "same outlines, straight line" shows how much of the score the two given outlines bring.
"""
import csv, json
import numpy as np
from mesh_tools import sdf, shape_blend
from score_timing import ROOT, load, patients, phase
from tee_to_bigus import plane_poses, sample

L, B = (json.load(open(ROOT / f"docs/{f}.json")) for f in ("locked_settings", "locked_baseline")); t = L["template"]
tpl = lambda c: np.interp(c["tau"], t["tau"], t["phase"]); rows = []
for n, d in patients("test"):
    M = np.load(d / "volumes.npz")["mask"] > 0; shape = M.shape[1:]; W, H, P = plane_poses(shape, "rotational", 180, 180)
    c, r = load(n, d, L["motion"]["tag"]), load(n, d, B["tag"])
    a, b = (sdf(shape_blend({i: sample(M[k].astype(np.float32), P[i], W, H, 1) > .5 for i in range(0, 180, 30)}, 180, shape, W)) for k in (0, c["es"]))
    S = {"ours": phase(c, **L["timing"], prior=tpl), "tracking": phase(r, **B["timing"], prior=tpl), "straight line": c["lin"]}
    dice = lambda x, y: 2 * (x & y).sum() / (x.sum() + y.sum())
    rows.append([n] + [float(np.mean([dice((1 - s[i]) * a + s[i] * b > 0, M[i]) for i in np.flatnonzero(c["mid"])])) for s in S.values()])
    print(n, [round(x, 4) for x in rows[-1][1:]], flush=True)
E = np.array([x[1:] for x in rows])
for k, e in zip(S, E.T): print(f"{k:14s} mean {100 * e.mean():.2f}%  range {100 * e.min():.1f}-{100 * e.max():.1f}")
with open(ROOT / "docs/test_overlap_results.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["patient"] + list(S)); w.writerows([[x[0]] + [round(v, 4) for v in x[1:]] for x in rows])
