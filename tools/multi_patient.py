"""Heartbeat timing on many patients: cache the slow part (motion tracking) once per setting.

prep   train the Gaussians of the two outlined frames only (ED = frame 0, ES = smallest volume)
track  deform them to every frame with one motion setting and store the tracked volumes
Everything fast (how tracks become a volume curve, scoring) is in score_timing.py.

  .\\run_bigus.bat tools\\multi_patient.py --group tune --configs "base:" "fine:spacing=7"
"""
import argparse, json, sys, time
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch

from arguments import GeneralParams
from trainer.losses import Loss
from utils.gaussian_model import GaussianModel
from utils.renderer import Renderer
from utils.slice import Slice
from mesh_tools import grid_at, mesh_volume, sdf, shape_blend, surface
from motion_field import blur, blur_kernel, fit_motion
from tee_to_bigus import plane_poses, sample
from train_4d import N_ALL, seed_cloud, slice_frame, train

KEYS = ("xyz", "quaternion", "scale", "reflectivity", "c_scale")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["tune", "test"], required=True)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--configs", nargs="+", required=True)
    a = ap.parse_args()
    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    cfg.init_sx = cfg.init_sy = cfg.init_sz = 2.0; cfg.enable_densification = False
    pats = [(p["exam"][5:13], ROOT / "data/mp" / p["exam"][5:13]) for p in json.load(open(ROOT / "data/patients.json")) if p["group"] == a.group]
    if a.group == "tune":
        pats = [(d, ROOT / f"data/echo4d_{d}") for d in ("8d864b48", "15c32cdd", "c383e572")] + pats
    for name, path in pats:
        if (a.only and name not in a.only) or not (path / "meta.json").exists():
            continue
        out = ROOT / "output/mp" / name; out.mkdir(parents=True, exist_ok=True)
        todo = [c for c in a.configs if not (out / f"track_{c.split(':')[0]}.npz").exists()]
        if not todo:
            continue
        t0 = time.time()
        D = np.load(path / "volumes.npz"); V, M = D["vol"].astype(np.float32), D["mask"]; T, shape = len(V), V.shape[1:]
        ed, es = 0, int(np.argmin(M.sum((1, 2, 3))))
        W, H, poses = plane_poses(shape, "rotational", N_ALL, 180)
        mnp = np.mean([sample(V[0], poses[i], W, H, 1) > 0 for i in range(0, N_ALL, 5)], 0) >= .05; mask = torch.from_numpy(mnp)
        mk = lambda t, ids: [Slice(i, torch.from_numpy(x), torch.tensor(poses[i], dtype=torch.float32)) for i, x in slice_frame(V[t], poses, W, H, ids).items()]
        tr = list(range(0, N_ALL, 5)); data = {t: mk(t, tr) for t in range(T)}; held = {t: mk(t, range(2, N_ALL, 20)) for t in range(T)}
        ids = list(range(0, N_ALL, 30)); rends, srf = {}, {}
        for k in (ed, es):
            rend = Renderer(cfg, mask); f = out / f"frame_{k:02d}.pt"
            if f.exists():
                rend.GM = GaussianModel(cfg); d = torch.load(f)
                for q in KEYS: setattr(rend.GM, f"_{q}", d[q].cuda())
            else:
                torch.manual_seed(13); rng = np.random.default_rng(13); im = {s.fid: s.image.numpy() for s in data[k]}
                rend.init_training(*seed_cloud(im, poses, mnp, 262144, rng))
                rend.GM.set_c_scale(float(np.mean([s.image.numpy()[mnp].mean() for s in data[ed]])))
                train(rend, Loss(cfg, mask).cuda(), cfg, data[k], 3000, 1.0, rng)
                torch.save({q: v.cpu() for q, v in rend.get_state_dict().items()}, f)
            lab = {i: sample(M[k].astype(np.float32), poses[i], W, H, 1) > .5 for i in ids}
            v, fc = surface(sdf(shape_blend(lab, N_ALL, shape, W))); rends[k], srf[k] = rend, (torch.from_numpy(v).cuda(), fc)
        K, mf = blur_kernel(1.5), mask.float().cuda()
        for c in todo:
            tag, kw = c.split(":"); kw = {q: float(x) for q, x in (z.split("=") for z in kw.split(",") if z)}
            if "s1" in kw: kw["sigmas"] = (kw.pop("s1"), kw.pop("s2"))
            for q in ("steps", "batch"):
                if q in kw: kw[q] = int(kw[q])
            kw = dict(spacing=10, smooth=2e-5) | kw
            vol, err = {}, {}
            for k in (ed, es):
                rend, (v0, fc) = rends[k], srf[k]; X = rend.GM._xyz.detach().clone(); vt, e = np.zeros(T), np.zeros(T)
                vt[k] = mesh_volume(v0.cpu().numpy().astype(float), fc)
                for ts in (range(k + 1, T), range(k - 1, -1, -1)):
                    grid, rng = None, np.random.default_rng(13)
                    for t in ts:
                        rend.GM._xyz = X; grid = fit_motion(rend, cfg, data[t], shape, rng, init=grid, **kw)
                        with torch.no_grad():
                            rend.GM._xyz = X + grid_at(grid, shape, X)
                            e[t] = torch.stack([((blur((rend.render(s) - s.image_cuda)[None] * mf, K)) ** 2).sum() / mf.sum() for s in held[t]]).mean().item()
                            vt[t] = mesh_volume((v0 + grid_at(grid, shape, v0)).cpu().numpy().astype(float), fc)
                rend.GM._xyz = X; vol[k], err[k] = vt, e
            np.savez(out / f"track_{tag}.npz", ed=vol[ed], es=vol[es], err_ed=err[ed], err_es=err[es], es_frame=es)
        print(f">>> {name} {T} frames, {len(todo)} settings, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
