"""Image-quality metrics for BIGUS: PSNR, SSIM, and BFS.

BFS = 0.4·mean_sim + 0.4·exp(−5·W₁) + 0.2·rayleigh_conf
SCR samples are σ/μ over 32×32 patches at stride 16, patches with mean
< 0.05 are skipped. Rayleigh constant √((4 − π) / π) ≈ 0.5227.
"""

import math

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from trainer.losses import SSIM


# ---- BFS named constants ---------------------------------------------------
RAYLEIGH_SCR = math.sqrt((4.0 - math.pi) / math.pi)  # ≈ 0.5227, Wagner 1983
_W1_SCALE = 5.0     # dist_sim = exp(-W1_SCALE · W₁(SCR_r, SCR_g))
_BFS_W_MEAN     = 0.4
_BFS_W_DIST     = 0.4
_BFS_W_RAYLEIGH = 0.2


# Cached SSIM module; built on first call to avoid per-call window setup.
_SSIM: SSIM = None


def compute_psnr(
    pred: torch.Tensor,
    gt: torch.Tensor,
    max_val: float = 1.0,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    """Peak Signal-to-Noise Ratio in dB: ``20 · log10(max_val / sqrt(MSE))``.

    When ``mask`` is given, MSE is computed only over True pixels (so the
    score reflects quality on the region of interest, not the padded
    periphery).

    Args:
        pred: predicted image (any of ``[H,W]``, ``[C,H,W]``, ``[B,C,H,W]``).
        gt: ground-truth image, same shape as ``pred``.
        max_val: maximum possible pixel value (1.0 for normalized images).
        mask: optional ``[H, W]`` bool tensor.

    Returns:
        PSNR in dB. ``+inf`` if the MSE is exactly zero.
    """
    if mask is not None:
        mask_dev = mask.to(pred.device).bool()
        if pred.dim() == 4:    # [B, C, H, W]
            mask_bcast = mask_dev.unsqueeze(0).unsqueeze(0)
        elif pred.dim() == 3:  # [C, H, W]
            mask_bcast = mask_dev.unsqueeze(0)
        else:
            mask_bcast = mask_dev
        diff_sq = (pred - gt) ** 2
        mse = (diff_sq * mask_bcast.float()).sum() / (mask_dev.sum().float() + 1e-8)
    else:
        mse = torch.mean((pred - gt) ** 2)

    if mse == 0:
        return torch.tensor(float('inf'), device=pred.device)

    return 20 * torch.log10(
        torch.tensor(max_val, device=pred.device) / torch.sqrt(mse)
    )


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Structural Similarity Index (SSIM) in [0, 1] (1 = identical)."""
    global _SSIM
    if _SSIM is None:
        _SSIM = SSIM(window_size=11, size_average=True)
    return _SSIM(pred, gt)


def _extract_scr_pairs(rendered, gt, mask=None, patch_size=32, stride=None, min_mean=0.05):
    """Extract per-patch SCR values for one (rendered, gt) pair."""
    if stride is None:
        stride = patch_size // 2

    pr = _to_2d_numpy(rendered)
    pg = _to_2d_numpy(gt)
    mask_np = _to_2d_numpy(mask).astype(bool) if mask is not None else None

    H, W = pr.shape
    pr = pr.astype(np.float64)
    pg = pg.astype(np.float64)

    scr_r, scr_g = [], []
    for y in range(0, H - patch_size, stride):
        for x in range(0, W - patch_size, stride):
            patch_r = pr[y:y + patch_size, x:x + patch_size]
            patch_g = pg[y:y + patch_size, x:x + patch_size]
            if patch_g.mean() < min_mean or patch_r.mean() < min_mean:
                continue
            if mask_np is not None:
                if mask_np[y:y + patch_size, x:x + patch_size].mean() < 0.5:
                    continue
            scr_r.append(patch_r.std() / (patch_r.mean() + 1e-8))
            scr_g.append(patch_g.std() / (patch_g.mean() + 1e-8))

    return (np.array(scr_r, dtype=np.float64),
            np.array(scr_g, dtype=np.float64))


def _scr_to_bfs(scr_r, scr_g):
    """Compute the BFS composite from paired per-patch SCR arrays.

    Returns float('nan') if fewer than 5 patches are available.
    """
    if len(scr_r) < 5:
        return float('nan')
    mean_sim = 1.0 - abs(scr_r.mean() - scr_g.mean()) \
                       / (max(scr_r.mean(), scr_g.mean()) + 1e-8)
    w_dist = wasserstein_distance(scr_r, scr_g)
    dist_sim = float(np.exp(-w_dist * _W1_SCALE))
    rayleigh_conf = min(
        1.0,
        max(0.0, 1.0 - abs(scr_r.mean() - RAYLEIGH_SCR) / RAYLEIGH_SCR),
    )
    return float(
        _BFS_W_MEAN * mean_sim
        + _BFS_W_DIST * dist_sim
        + _BFS_W_RAYLEIGH * rayleigh_conf
    )


def compute_bfs(
    rendered,
    gt,
    mask=None,
    patch_size: int = 32,
    stride: int = None,
    min_mean: float = 0.05,
) -> float:
    """Backscattering Fidelity Score for a single (rendered, gt) pair, in [0, 1]."""
    scr_r, scr_g = _extract_scr_pairs(
        rendered, gt, mask=mask,
        patch_size=patch_size, stride=stride, min_mean=min_mean,
    )
    return _scr_to_bfs(scr_r, scr_g)


def _to_2d_numpy(x):
    """Reduce a 2-D image to a numpy ``(H, W)`` array.

    Accepts torch tensors (any of ``(H, W)``, ``(1, H, W)``, ``(B, 1, H, W)``,
    ``(B, H, W)``) or numpy arrays of the same shapes.
    """
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    while x.ndim > 2:
        # Collapse leading singleton or batch dims.
        if x.shape[0] == 1:
            x = x[0]
        else:
            x = x.mean(axis=0)  # last-resort: average over batch dim
    return x
