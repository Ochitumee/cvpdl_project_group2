"""Compare motion-field settings on already trained frames (output of train_4d.py).

Settings are ranked by a label-free score: blurred PSNR on held-out slices after moving the
Gaussians of frame t-1 to frame t. Tracking against the reference masks is printed for
information only.
"""
import argparse, csv, itertools, json, sys, time
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
from skimage.measure import marching_cubes
from arguments import GeneralParams
from utils.renderer import Renderer
from utils.slice import Slice
from mesh_tools import grid_at, mesh_volume
from motion_field import blur, blur_kernel, fit_motion
from tee_to_bigus import plane_poses, sample
from train_4d import N_ALL, slice_frame


def load(rend, path, gamma=None):
    d = torch.load(path); gm = rend.GM
    for k in ("xyz", "quaternion", "scale", "reflectivity"):
        setattr(gm, f"_{k}", d[k].cuda())
    gm._c_scale = d["c_scale"].cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--key", type=int, default=0, help="anchor frame (labeled)")
    ap.add_argument("--last", type=int, default=11, help="track from --key to this frame")
    ap.add_argument("--configs", nargs="+", required=True, help='each like "smooth=1e-5,lr=0.3,init=1"')
    a = ap.parse_args()
    parser = ArgumentParser(); cfg = GeneralParams(parser).extract(parser.parse_args([]))
    D = np.load(Path(a.data) / "volumes.npz"); V, M = D["vol"].astype(np.float32), D["mask"]; shape = V.shape[1:]
    vox = json.load(open(Path(a.data) / "meta.json"))["spacing_mm"] ** 3 / 1000
    W, H, poses = plane_poses(shape, "rotational", N_ALL, 180)
    mask = torch.from_numpy(np.mean([sample(V[0], poses[i], W, H, 1) > 0 for i in range(0, N_ALL, 5)], 0) >= .05)
    tr, te = list(range(0, N_ALL, 5)), list(range(2, N_ALL, 10))
    mk = lambda im: [Slice(i, torch.from_numpy(x), torch.tensor(poses[i], dtype=torch.float32)) for i, x in im.items()]
    step = 1 if a.last > a.key else -1; ts = list(range(a.key + step, a.last + step, step))
    data = {t: (mk(slice_frame(V[t], poses, W, H, tr)), mk(slice_frame(V[t], poses, W, H, te))) for t in ts}
    sd = gaussian_filter((edt(M[a.key]) - edt(~M[a.key])).astype(np.float32), 1.0)
    v0, f, _, _ = marching_cubes(np.pad(sd, 2, constant_values=-5), 0.0); v0 = torch.from_numpy((v0 - 2).astype(np.float32)).cuda()
    ref = M.sum((1, 2, 3)) * vox; K = blur_kernel(1.5); mk_ = mask.float().cuda()
    for ci, conf in enumerate(a.configs):
        kw = {k: float(x) for k, x in (c.split("=") for c in conf.split(",") if c)}
        carry = kw.pop("init", 0); canon = kw.pop("canon", 0)   # canon: always deform frame 0 -> t
        if "s1" in kw: kw["sigmas"] = (kw.pop("s1"), kw.pop("s2"))
        for k in ("steps", "batch"): kw[k] = int(kw[k]) if k in kw else dict(steps=60, batch=12)[k]
        rng = np.random.default_rng(13); v, grid, sc, ml, t0 = v0.clone(), None, [], [], time.time()
        for t in ts:
            rend = Renderer(cfg, mask); from utils.gaussian_model import GaussianModel
            rend.GM = GaussianModel(cfg); load(rend, Path(a.model) / f"frame_{a.key if canon else t - step:02d}.pt")
            grid = fit_motion(rend, cfg, data[t][0], shape, rng, init=grid * (1 if canon else carry) if (carry or canon) and grid is not None else None, **kw)
            with torch.no_grad():
                rend.GM._xyz = rend.GM._xyz + grid_at(grid, shape, rend.GM._xyz)
                e = [((blur((rend.render(s) - s.image_cuda)[None] * mk_, K)) ** 2).sum() / mk_.sum() for s in data[t][1]]
                sc.append(-10 * np.log10(torch.stack(e).mean().item())); v = v0 + grid_at(grid, shape, v0) if canon else v + grid_at(grid, shape, v)
            ml.append(mesh_volume(v.cpu().numpy().astype(float), f) * vox)
        np.savez(Path(a.model) / f"tune_{ci}.npz", v=v.cpu().numpy(), f=f, t=a.last, grid=grid.cpu().numpy())
        print(f">>> {conf:45s} held-out {np.mean(sc):.3f} dB | (info) volume {v0_ml(v0, f, vox):.0f}->{ml[-1]:.0f} ml, "
              f"ref {ref[a.key]:.0f}->{ref[a.last]:.0f} | {(time.time() - t0) / len(ts):.1f} s/frame", flush=True)


def v0_ml(v, f, vox):
    return mesh_volume(v.cpu().numpy().astype(float), f) * vox


if __name__ == "__main__":
    main()
