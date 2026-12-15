"""Turn cached motion tracks into a heart phase s(t) (0 = fullest, 1 = most squeezed) and score it.

The two outlined shapes are the same for every method, so only the timing differs. Error is the
volume error on frames that were not outlined, as % of the stroke volume (fullest - most squeezed),
so that big and small hearts count equally.

  ours      tracked volume progress, optionally corrected by settings learned on the tuning group
  linear    straight line in time (fullest -> most squeezed -> fullest)
  template  average heartbeat of the tuning group, no images needed: the baseline to beat once
            we are allowed to tune on other patients
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))
GRID = np.linspace(0, 1, 41)


def patients(group):
    p = [(x["exam"][5:13], ROOT / "data/mp" / x["exam"][5:13]) for x in json.load(open(ROOT / "data/patients.json")) if x["group"] == group]
    if group == "tune":
        p = [(d, ROOT / f"data/echo4d_{d}") for d in ("8d864b48", "15c32cdd", "c383e572")] + p
    return [(n, d) for n, d in p if (d / "meta.json").exists()]


def blend_curve(name, path, n=101):
    """Volume (ml) of the blend of the two outlined shapes for s = 0..1 (it is not linear in s)."""
    f = ROOT / "output/mp" / name / "blend_curve.npy"
    if not f.exists():
        from mesh_tools import sdf, shape_blend
        from tee_to_bigus import plane_poses, sample
        M = np.load(path / "volumes.npz")["mask"]; shape = M.shape[1:]
        vox = json.load(open(path / "meta.json"))["spacing_mm"] ** 3 / 1000
        W, H, P = plane_poses(shape, "rotational", 180, 180)
        a, b = (sdf(shape_blend({i: sample(M[k].astype(np.float32), P[i], W, H, 1) > .5 for i in range(0, 180, 30)}, 180, shape, W))
                for k in (0, int(np.argmin(M.sum((1, 2, 3))))))
        np.save(f, [((1 - q) * a + q * b > 0).sum() * vox for q in np.linspace(0, 1, n)])
    return np.load(f)


def load(name, path, tag):
    f = ROOT / "output/mp" / name / f"track_{tag}.npz"
    if not f.exists():
        return None
    z = np.load(f); m = json.load(open(path / "meta.json")); ref = np.array(m["mask_ml"]); es = int(z["es_frame"]); T = len(ref)
    i = np.arange(T); V = blend_curve(name, path); q = np.linspace(0, 1, len(V))
    return dict(V=V, sv=ref[0] - ref[es], name=name, ref=ref, es=es, T=T, ed_t=z["ed"], es_t=z["es"], true=np.interp(-ref, -V, q),
                lin=np.interp(i, [0, es, T - 1], [0, 1, 0]), tau=np.where(i <= es, i / es, 1 + (i - es) / max(1, T - 1 - es)),
                mid=(i != 0) & (i != es), err=float(np.mean([z["err_ed"][1:].mean(), np.delete(z["err_es"], es).mean()])))


def progress(v, es):
    return (v[0] - v) / (v[0] - v[es])


def phase(c, w=0.5, gamma_in=1.0, gamma_out=1.0, mix=0.0, prior=None):
    """w: weight of the track from the fullest frame; gamma < 1 speeds up the early squeeze
    (gamma_in) or keeps the chamber small for longer while filling (gamma_out); mix: share of prior."""
    s = w * np.clip(progress(c["ed_t"], c["es"]), 0, 1) + (1 - w) * np.clip(progress(c["es_t"], c["es"]), 0, 1)
    i = np.arange(c["T"]); s = np.where(i <= c["es"], s ** gamma_in, s ** gamma_out)
    return (1 - mix) * s + mix * (prior(c) if prior else c["lin"])


def template(cs):
    """Mean true phase of the given (tuning) patients on normalized time."""
    a = np.mean([np.interp(GRID, c["tau"][: c["es"] + 1], c["true"][: c["es"] + 1]) for c in cs], 0)
    b = np.mean([np.interp(GRID + 1, c["tau"][c["es"]:], c["true"][c["es"]:]) for c in cs], 0)
    return lambda c: np.where(c["tau"] <= 1, np.interp(c["tau"], GRID, a), np.interp(c["tau"] - 1, GRID, b))


def error(c, s):
    """Mean volume error on the frames that were not outlined, % of stroke volume."""
    ml = np.interp(s, np.linspace(0, 1, len(c["V"])), c["V"])
    return 100 * np.abs(ml - c["ref"])[c["mid"]].mean() / c["sv"]
