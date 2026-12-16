"""Geometry helpers shared by the 4D tools (no CUDA kernel, no echoxflow needed)."""
import numpy as np
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter


def mesh_mask(points, faces, shape):
    """Voxels inside a closed triangle mesh: parity of crossings along y, per (x, z) column."""
    X, Y, Z = shape
    flips = np.zeros((X, Y + 1, Z), np.int32)
    eps = 1e-4                                      # keep grid lines off shared vertices/edges
    for a, b, c in points[faces]:
        x0, x1 = int(np.ceil(min(a[0], b[0], c[0]) - eps)), int(np.floor(max(a[0], b[0], c[0]) - eps))
        z0, z1 = int(np.ceil(min(a[2], b[2], c[2]) - 1.7 * eps)), int(np.floor(max(a[2], b[2], c[2]) - 1.7 * eps))
        det = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])
        if abs(det) < 1e-12:
            continue
        for xi in range(max(x0, 0), min(x1, X - 1) + 1):
            for zi in range(max(z0, 0), min(z1, Z - 1) + 1):
                px, pz = xi + eps - a[0], zi + 1.7 * eps - a[2]
                u = (px * (c[2] - a[2]) - (c[0] - a[0]) * pz) / det
                v = ((b[0] - a[0]) * pz - px * (b[2] - a[2])) / det
                if u < 0 or v < 0 or u + v > 1:
                    continue
                y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])
                flips[xi, int(np.clip(np.ceil(y), 0, Y)), zi] += 1
    return (np.cumsum(flips, axis=1)[:, :Y] % 2).astype(bool)


def shape_blend(labels, n_all, shape, W):
    """Voxel volume from labeled rotational slices: signed distance, linear in angle."""
    X, Y, Z = shape
    sd = {i: (edt(m) - edt(~m)).astype(np.float32) for i, m in labels.items()}
    x, z = np.meshgrid(np.arange(X) - X / 2, np.arange(Z) - Z / 2, indexing="ij")
    ang = np.arctan2(z, x) / np.pi * n_all                     # in slices, (-n_all, n_all]
    r = np.hypot(x, z)
    sgn = np.where(ang < 0, -1.0, 1.0); ang = np.where(ang < 0, ang + n_all, ang)
    flip = ang >= n_all; ang = np.where(flip, 0, ang); sgn = np.where(flip, -sgn, sgn)
    ids = sorted(sd)
    ext = [(ids[-1] - n_all, ids[-1], -1.0)] + [(i, i, 1.0) for i in ids] + [(ids[0] + n_all, ids[0], -1.0)]
    out = np.zeros((X, Z, Y), np.float32)

    def col(i, u):
        u = np.clip(u, 0, W - 1); u0 = np.minimum(u.astype(int), W - 2); f = (u - u0)[:, None]
        return (1 - f) * sd[i].T[u0] + f * sd[i].T[u0 + 1]
    for (a0, i0, s0), (a1, i1, s1) in zip(ext[:-1], ext[1:]):
        sel = (ang >= a0) & (ang < a1)
        if sel.any():
            t = ((ang[sel] - a0) / (a1 - a0))[:, None]; rr = r[sel] * sgn[sel]
            out[sel] = (1 - t) * col(i0, rr * s0 + W / 2) + t * col(i1, rr * s1 + W / 2)
    return out.transpose(0, 2, 1) > 0


def mesh_volume(points, faces):
    """Volume of a closed mesh in voxels (divergence theorem)."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6


def grid_at(grid, shape, pts):
    """Displacement (N, 3) in voxels at points (N, 3). grid: (1, 3, gx, gy, gz)."""
    import torch
    import torch.nn.functional as F
    size = torch.tensor(shape, dtype=torch.float32, device=pts.device) - 1
    p = (2 * pts / size - 1).flip(-1)[None, None, None]           # grid_sample wants (z, y, x)
    return F.grid_sample(grid, p, align_corners=True, padding_mode="border")[0, :, 0, 0].T


def sdf(m):
    """Smoothed signed distance (voxels), positive inside."""
    return gaussian_filter((edt(m) - edt(~m)).astype(np.float32), 1.0)


def surface(sd):
    from skimage.measure import marching_cubes
    v, f, _, _ = marching_cubes(np.pad(sd, 2, constant_values=-5), 0.0)
    return (v - 2).astype(np.float32), f.astype(int)


def push_out(points, sd, margin):
    """Move points that lie inside another chamber (signed distance sd, voxels, positive inside) to `margin` outside it."""
    from scipy.ndimage import map_coordinates
    g, p = np.gradient(sd), points.copy()
    for _ in range(12):
        d = map_coordinates(sd, p.T, order=1, mode="nearest") + margin; k = d > .02
        if not k.any(): break
        n = np.stack([map_coordinates(a, p[k].T, order=1, mode="nearest") for a in g], 1)
        p[k] -= d[k, None] * n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-6)
    return p
