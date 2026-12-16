"""Baseline without Gaussians: standard image registration on the same slices as multi_patient.py.

Each frame's 36 training slices are interpolated into a volume. A coarse control grid (same kind as
motion_field.py) is fitted so that the outlined frame, moved by the grid, matches the other frame.
Outlines, starting surfaces, output files and scoring are the same as for our method.

  mode=0  every frame directly from the outlined frame (like ours)
  mode=1  frame to frame, adding up the steps
  mode=2  half of each, the combination used for the FeEcho4D labels (Hasan et al., TMI 2026, eq. 2)
  loss=0  squared difference     loss=1  local normalized cross-correlation (usual for ultrasound/MRI)

  .venv\\Scripts\\python.exe tools\\track_register.py --group tune --configs "r_base:" "r_ncc:loss=1,smooth=1e-3"
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigus")); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
import torch
import torch.nn.functional as F

from mesh_tools import grid_at, mesh_volume, sdf, shape_blend, surface
from score_timing import patients
from tee_to_bigus import plane_poses, sample

N_ALL = 180


def slices_to_volume(im, shape, W):
    """Volume from evenly spaced rotational slices, linear in angle. im: (n, H, W) on the GPU."""
    X, Y, Z = shape; n = len(im)
    x, z = torch.meshgrid(torch.arange(X, device="cuda") - X / 2, torch.arange(Z, device="cuda") - Z / 2, indexing="ij")
    a, r = torch.atan2(z, x) / torch.pi * n, torch.hypot(x, z)
    neg = a < 0; a = torch.where(neg, a + n, a); sg = torch.where(neg, -1., 1.)
    i0 = a.floor().long(); f = a - i0; out = 0
    for i, w in ((i0, 1 - f), (i0 + 1, f)):
        s = torch.where((i // n) % 2 == 1, -sg, sg); u = r * s + W / 2; ok = (u >= 0) & (u <= W - 1)
        u = u.clamp(0, W - 1); u0 = u.floor().long().clamp(max=W - 2); g = u - u0; j = i % n
        out = out + (w * ok)[..., None] * ((1 - g)[..., None] * im[j, :, u0] + g[..., None] * im[j, :, u0 + 1])
    return out.permute(0, 2, 1)                                   # (X, Y, Z)


def blur3(v, sigma):
    r = int(3 * sigma); x = torch.arange(-r, r + 1, dtype=torch.float32, device="cuda"); k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k /= k.sum()
    for d in range(3):
        s = [1, 1, 1, 1, 1]; s[2 + d] = -1; p = [0, 0, 0]; p[d] = r
        v = F.conv3d(v, k.view(s), padding=p)
    return v


def lncc(a, b, m, r=4):
    box = lambda v: F.avg_pool3d(v, 2 * r + 1, 1, r)
    n = box(m).clamp_min(1e-3); A, B = box(a * m) / n, box(b * m) / n
    va, vb = box(a * a * m) / n - A * A, box(b * b * m) / n - B * B; c = box(a * b * m) / n - A * B
    return -((c * c / (va.clamp_min(0) * vb.clamp_min(0) + 1e-5)) * m).sum() / m.sum()


def register(a, b, m, shape, pts, init, spacing=10, smooth=2e-5, steps=100, lr=.15, loss=0):
    """a, b: lists of blurred (1,1,x,y,z) volumes, coarse to fine, sampled at pts. Returns the grid."""
    dims = [max(3, round(n / spacing) + 1) for n in shape]
    g = (torch.zeros(1, 3, *dims, device="cuda") if init is None else init.clone()).requires_grad_(True)
    opt = torch.optim.Adam([g], lr=lr); size = torch.tensor(shape, dtype=torch.float32, device="cuda") - 1; out = m[0].shape[2:]
    for k in range(int(steps)):
        for q in opt.param_groups: q["lr"] = lr * .1 ** (k / steps)
        s = min(len(a) - 1, int(k * len(a) // steps))
        p = (2 * (pts + grid_at(g, shape, pts)) / size - 1).flip(-1).view(1, *out, 3)
        w = F.grid_sample(b[s], p, align_corners=True); mm = m[0] * (F.grid_sample(m[1], p, align_corners=True) > .5)
        e = lncc(a[s], w, mm) if loss else ((w - a[s]) ** 2 * mm).sum() / mm.sum().clamp_min(1)
        e = e + smooth * sum((g.diff(dim=i) ** 2).mean() for i in (2, 3, 4))
        opt.zero_grad(); e.backward(); opt.step()
    return g.detach()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=["tune", "test"], required=True)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--configs", nargs="+", required=True); a = ap.parse_args()
    if a.group == "test":                                        # the test group is scored once, with locked settings
        L = json.load(open(ROOT / "docs/locked_baseline.json")); a.configs = [L["config"]]
    for name, path in patients(a.group):
        out = ROOT / "output/mp" / name; todo = [c for c in a.configs if not (out / f"track_{c.split(':')[0]}.npz").exists()]
        if (a.only and name not in a.only) or not todo: continue
        t0 = time.time(); D = np.load(path / "volumes.npz"); V, M = D["vol"], D["mask"]; T, shape = len(V), V.shape[1:]
        ed, es = 0, int(np.argmin(M.sum((1, 2, 3)))); W, H, P = plane_poses(shape, "rotational", N_ALL, 180); tr = range(0, N_ALL, 5)
        fan = np.mean([sample(V[0].astype(np.float32), P[i], W, H, 1) > 0 for i in tr], 0) >= .05
        st = 2; ax = [torch.arange(0, n, st, device="cuda", dtype=torch.float32) for n in shape]
        pts = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        mask = (slices_to_volume(torch.from_numpy(np.repeat(fan[None].astype(np.float32), len(tr), 0)).cuda(), shape, W) > .5).float()[None, None]
        vol = [slices_to_volume(torch.from_numpy(np.stack([np.clip(sample(V[t].astype(np.float32), P[i], W, H, 1) / 255, 0, 1) for i in tr]).astype(np.float32)).cuda(), shape, W)[None, None] * mask for t in range(T)]
        bl = [[(blur3(v, s) / blur3(mask, s).clamp_min(1e-3) * mask).half() for s in (3., 1.5)] for v in vol]; m = (mask[:, :, ::st, ::st, ::st], mask)
        full = lambda t: [x.float() for x in bl[t]]; low = lambda t: [x.float()[:, :, ::st, ::st, ::st] for x in bl[t]]
        ids = range(0, N_ALL, 30); srf = {}
        for k in (ed, es):
            v, fc = surface(sdf(shape_blend({i: sample(M[k].astype(np.float32), P[i], W, H, 1) > .5 for i in ids}, N_ALL, shape, W)))
            srf[k] = torch.from_numpy(v).cuda(), fc
        for c in todo:
            tag, kw = c.split(":"); kw = {q: float(x) for q, x in (z.split("=") for z in kw.split(",") if z)}; mode = int(kw.pop("mode", 0)); r = {}
            for k in (ed, es):
                v0, fc = srf[k]; vt = np.zeros(T); vt[k] = mesh_volume(v0.cpu().numpy().astype(float), fc)
                for ts, d in ((range(k + 1, T), 1), (range(k - 1, -1, -1), -1)):
                    g, x = None, v0
                    for t in ts:
                        if mode != 1:
                            g = register(low(k), full(t), m, shape, pts, g, **kw); xa = v0 + grid_at(g, shape, v0)
                        if mode != 0:
                            h = register(low(t - d), full(t), m, shape, pts, None, **kw); xp = x + grid_at(h, shape, x)
                        x = xa if mode == 0 else xp if mode == 1 else .5 * xa + .5 * xp
                        vt[t] = mesh_volume(x.cpu().numpy().astype(float), fc)
                r[k] = vt
            np.savez(out / f"track_{tag}.npz", ed=r[ed], es=r[es], err_ed=np.zeros(T), err_es=np.zeros(T), es_frame=es)
            if a.only: print(tag, "from fullest:", r[ed].round(-1).astype(int).tolist())
        print(f">>> {name} {T} frames, {len(todo)} settings, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
