"""The beating left-ventricle chamber from labels on two moments only (fullest + most squeezed).

1. Outline a few slices at end-diastole (ED, fullest) and end-systole (ES, most squeezed), the two
   moments clinics outline to measure ejection fraction, and build both 3D shapes from them.
2. Deform the ED Gaussians to every frame, and the ES Gaussians to every frame, using the images
   only (motion_field.py). Walls that leave the ultrasound cone cannot be tracked, so the amount of
   motion is underestimated, but its timing is usable: it gives the phase s(t), 0 = ED, 1 = ES.
3. Chamber in frame t = blend of the two shapes (signed distance) with weight s(t).
With --locked (Exp 8) only the ED track is used, averaged with the typical heartbeat of the tuning
patients. Comparison: the same two shapes, blended linearly in time (ED -> ES -> last frame = ED).
EF comes from the two labeled shapes; what the model adds is every frame in between.

  .\\run_bigus.bat tools\\beat_4d.py --data data/echo4d_8d864b48 --model output/4d_full --ed 0 --es 11 \
      --locked docs/locked_settings.json
"""
import argparse, csv, json, sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch

from arguments import GeneralParams
from utils.gaussian_model import GaussianModel
from utils.renderer import Renderer
from utils.slice import Slice
from mesh_tools import grid_at, mesh_volume, sdf, shape_blend, surface
from motion_field import fit_motion
from tee_to_bigus import plane_poses, sample
from train_4d import N_ALL, slice_frame


def dice(a, b):
    return 2 * (a & b).sum() / max(1, a.sum() + b.sum())


def track(a, cfg, mask, frames, data, key, v0, f, shape):
    """Tracked chamber volume (voxels) in every frame, deforming the Gaussians of frame `key`."""
    rend = Renderer(cfg, mask); rend.GM = gm = GaussianModel(cfg)
    d = torch.load(Path(a.model) / f"frame_{key:02d}.pt")
    for k in ("xyz", "quaternion", "scale", "reflectivity"):
        setattr(gm, f"_{k}", d[k].cuda())
    gm._c_scale = d["c_scale"].cuda()
    v0 = torch.from_numpy(v0).cuda(); vol = {key: mesh_volume(v0.cpu().numpy().astype(float), f)}
    for ts in (range(key + 1, frames), range(key - 1, -1, -1)):
        grid, rng = None, np.random.default_rng(13)
        for t in ts:
            grid = fit_motion(rend, cfg, data[t], shape, rng, init=grid, spacing=a.spacing, smooth=a.smooth)
            vol[t] = mesh_volume((v0 + grid_at(grid, shape, v0)).cpu().numpy().astype(float), f)
            torch.save(grid.cpu(), Path(a.model) / f"field_{key:02d}_to_{t:02d}.pt")
    return np.array([vol[t] for t in range(frames)])


def match_volume(sd, n):
    """Shift the blended signed distance so that the shape has n voxels."""
    return sd - np.partition(sd.ravel(), -int(n))[-int(n)] + 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--ed", type=int, required=True); ap.add_argument("--es", type=int, required=True)
    ap.add_argument("--label_views", type=int, default=6)
    ap.add_argument("--views", type=int, default=36)
    ap.add_argument("--spacing", type=float, default=10); ap.add_argument("--smooth", type=float, default=2e-5)
    ap.add_argument("--locked", help="docs/locked_settings.json: the Exp 8 settings (recommended)")
    ap.add_argument("--match_volume", action="store_true", help="keep the blended shape but set its volume from s(t); for "
                    "chambers that also slide (right ventricle), where plain blending loses volume halfway (Exp 11)")
    a = ap.parse_args()
    L = json.load(open(a.locked)) if a.locked else None
    if L:
        a.spacing, a.smooth = L["motion"]["spacing"], L["motion"]["smooth"]
    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    D = np.load(Path(a.data) / "volumes.npz"); V, M = D["vol"].astype(np.float32), D["mask"]
    meta = json.load(open(Path(a.data) / "meta.json")); vox = meta["spacing_mm"] ** 3 / 1000
    T, shape = len(V), V.shape[1:]
    W, H, poses = plane_poses(shape, "rotational", N_ALL, 180)
    mask = torch.from_numpy(np.mean([sample(V[0], poses[i], W, H, 1) > 0 for i in range(0, N_ALL, 5)], 0) >= .05)
    tr = np.round(np.linspace(0, N_ALL, a.views, endpoint=False)).astype(int).tolist()
    data = {t: [Slice(i, torch.from_numpy(x), torch.tensor(poses[i], dtype=torch.float32))
                for i, x in slice_frame(V[t], poses, W, H, tr).items()] for t in range(T)}
    ids = np.round(np.linspace(0, N_ALL, a.label_views, endpoint=False)).astype(int).tolist()
    sd = {k: sdf(shape_blend({i: sample(M[k].astype(np.float32), poses[i], W, H, 1) > .5 for i in ids}, N_ALL, shape, W))
          for k in (a.ed, a.es)}                                   # the only labels used
    vt = {k: track(a, cfg, mask, T, data, k, *surface(sd[k]), shape) for k in ((a.ed,) if L else (a.ed, a.es))}
    prog = [np.clip((v - v[a.ed]) / (v[a.es] - v[a.ed]), 0, 1) for v in vt.values()]
    s = np.mean(prog, 0)
    if L:                                                          # Exp 8: ED track + typical heartbeat
        i, q = np.arange(T), L["timing"]
        tau = np.where(i <= a.es, i / a.es, 1 + (i - a.es) / max(1, T - 1 - a.es))
        s = np.where(i <= a.es, s ** q["gamma_in"], s ** q["gamma_out"])
        s = (1 - q["mix"]) * s + q["mix"] * np.interp(tau, L["template"]["tau"], L["template"]["phase"])
    lin = np.interp(np.arange(T), [a.ed, a.es, T - 1], [0, 1, 0])
    ref = [m.sum() * vox for m in M]
    rows, pts, faces, off = [], [], [], [[0, 0]]
    for t in range(T):
        ours, base = ((1 - w[t]) * sd[a.ed] + w[t] * sd[a.es] for w in (s, lin))
        if a.match_volume:
            n0, n1 = (sd[a.ed] > 0).sum(), (sd[a.es] > 0).sum()
            ours, base = (match_volume(x, (1 - w[t]) * n0 + w[t] * n1) for x, w in ((ours, s), (base, lin)))
        rows.append(dict(frame=t, time_s=meta["time_s"][t], ref_ml=ref[t], phase=s[t],
                         ours_ml=(ours > 0).sum() * vox, ours_dice=dice(ours > 0, M[t]),
                         linear_ml=(base > 0).sum() * vox, linear_dice=dice(base > 0, M[t]),
                         rawtrack_ed_ml=vt[a.ed][t] * vox, rawtrack_es_ml=vt.get(a.es, np.full(T, np.nan))[t] * vox))
        v, f = surface(ours); pts.append(v); faces.append(f); off.append([off[-1][0] + len(v), off[-1][1] + len(f)])
        r = rows[-1]
        print(f">>> {t:2d} ref {ref[t]:5.1f} | ours {r['ours_ml']:5.1f} ml dice {r['ours_dice']:.3f} | linear "
              f"{r['linear_ml']:5.1f} ml dice {r['linear_dice']:.3f} | raw tracks {r['rawtrack_ed_ml']:5.1f} {r['rawtrack_es_ml']:5.1f}")
    out = Path(a.model)
    with open(out / "beat.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader()
        w.writerows([{k: round(float(x), 4) for k, x in r.items()} for r in rows])
    np.savez_compressed(out / "beat_mesh.npz", points=np.concatenate(pts), faces=np.concatenate(faces), offsets=np.array(off))
    ef = lambda k: 100 * (1 - min(r[k] for r in rows) / max(r[k] for r in rows))
    mid = [r for r in rows if r["frame"] not in (a.ed, a.es)]
    print(f">>> EF: reference {ef('ref_ml'):.1f}% | from our curve {ef('ours_ml'):.1f}%")
    for k in ("ours", "linear"):
        print(f">>> {k:6s} on the {len(mid)} unlabeled frames: mean volume error "
              f"{np.mean([abs(r[k + '_ml'] - r['ref_ml']) for r in mid]):.1f} ml (max "
              f"{max(abs(r[k + '_ml'] - r['ref_ml']) for r in mid):.1f}), mean Dice {np.mean([r[k + '_dice'] for r in mid]):.3f}")


if __name__ == "__main__":
    main()
