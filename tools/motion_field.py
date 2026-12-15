"""Smooth 3D motion between two heartbeat frames, learned from ultrasound slices only (no labels).

The Gaussians of frame t-1 are moved by a coarse control grid (trilinear interpolation) so that
their renders match the training slices of frame t. Renders and slices are blurred first: speckle
changes from frame to frame, walls and valves do not.
"""
import torch
import torch.nn.functional as F

from cuda.gaussian_splatting_wrapper import bigr_evaluate
from mesh_tools import grid_at


def blur_kernel(sigma):
    r = int(3 * sigma); x = torch.arange(-r, r + 1, dtype=torch.float32, device="cuda")
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); return k / k.sum()


def blur(im, k):                                                  # im: (1, 1, H, W)
    r = len(k) // 2
    return F.conv2d(F.conv2d(im, k[None, None, None], padding=(0, r)), k[None, None, :, None], padding=(r, 0))


def fit_motion(rend, cfg, slices, shape, rng, steps=60, batch=12, spacing=16, lr=0.15, smooth=2e-4,
               sigmas=(3.0, 1.5), init=None):
    gm, mask = rend.GM, rend.mask.float().cuda()
    xyz, q, s, r = (x.detach() for x in (gm._xyz, gm._quaternion, gm._scale, gm._reflectivity))
    dims = [max(3, round(n / spacing) + 1) for n in shape]
    grid = (torch.zeros(1, 3, *dims, device="cuda") if init is None else init.clone()).requires_grad_(True)
    opt = torch.optim.Adam([grid], lr=lr)
    order, stages = [], len(sigmas)
    for k in range(steps):
        ks = blur_kernel(sigmas[min(stages - 1, k * stages // steps)])
        norm = blur(mask[None, None], ks).clamp_min(1e-3)
        for g in opt.param_groups:
            g["lr"] = lr * 0.1 ** (k / steps)
        pts = xyz + grid_at(grid, shape, xyz)
        leaf = pts.detach().requires_grad_(True)                  # one grid pass for the whole batch
        for _ in range(batch):
            if not order:
                order = list(rng.permutation(len(slices)))
            sl = slices[order.pop()]
            S = bigr_evaluate(leaf, q, s, r, sl.W2P, sigma_E=cfg.elevation_sigma, img_W=sl.W, img_H=sl.H,
                              kappa_min=cfg.kappa_min, min_contribution=cfg.min_contribution,
                              chi2_2d_thresh=cfg.chi2_2d_thresh).view(1, 1, sl.H, sl.W)
            im = (1 - torch.exp(-gm._c_scale * torch.relu(S))) * mask
            d = blur(im - sl.image_cuda[None] * mask, ks) / norm
            ((d * d * mask).sum() / mask.sum() / batch).backward()
        opt.zero_grad()
        pts.backward(leaf.grad)
        reg = smooth * sum((grid.diff(dim=i) ** 2).mean() for i in (2, 3, 4))
        reg.backward()
        opt.step()
    return grid.detach()
