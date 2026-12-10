"""Loss functions for BIGUS.

Combines L1, SSIM (DSSIM), and a choice of frequency-domain loss (Spectral
or Focal Frequency) under a unified, mask-aware :class:`Loss`.

Design notes:
  * All component losses are normalized to roughly the same [0, 1] scale,
    so lambda weights have intuitive magnitudes.
  * L1 is *always* part of the total — the additive formula is
    ``total = L1 + lambda_dssim · DSSIM + lambda_freq · Freq``.
  * When a fan mask is supplied, every component computes over the anatomy
    region only (no L1 dilution, no SSIM boundary corruption from windows
    straddling the mask edge, no FFL spectral ringing from the zero-padded
    periphery).

Standalone metric functions (PSNR / SSIM, with BFS landing here) live in
:mod:`trainer.metrics`.
"""

from math import exp
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def validate_inputs(pred: torch.Tensor, gt: torch.Tensor, name: str = "loss") -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate and reshape (pred, gt) to 4D, matching dtype/device.

    Raises ``ValueError`` on NaN/Inf or shape mismatch.
    """
    if torch.isnan(pred).any():
        raise ValueError(f"[{name}] Predicted image contains NaN values")
    if torch.isnan(gt).any():
        raise ValueError(f"[{name}] Ground truth image contains NaN values")
    if torch.isinf(pred).any():
        raise ValueError(f"[{name}] Predicted image contains Inf values")
    if torch.isinf(gt).any():
        raise ValueError(f"[{name}] Ground truth image contains Inf values")

    # Promote (C, H, W) to (B, C, H, W).
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if gt.dim() == 3:
        gt = gt.unsqueeze(0)

    if pred.shape != gt.shape:
        raise ValueError(f"[{name}] Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    gt = gt.to(pred.device).to(pred.dtype)
    return pred, gt


def safe_divide(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Safely divide two tensors, avoiding division by zero."""
    return numerator / (denominator + eps)


# ============================================================================
# L1 AND L2 LOSS FUNCTIONS
# ============================================================================

def l1_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """L1 (Mean Absolute Error) loss: ``mean(|pred - gt|)``."""
    return torch.abs(pred - gt).mean()


# ============================================================================
# SSIM LOSS
# ============================================================================

def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    """Create a 1D Gaussian kernel."""
    gauss = torch.Tensor([
        exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) 
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    """Create a 2D Gaussian window for SSIM computation."""
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def _compute_ssim_internal(
    img1: torch.Tensor, 
    img2: torch.Tensor, 
    window: torch.Tensor, 
    window_size: int, 
    channel: int,
    size_average: bool = True
) -> torch.Tensor:
    """Internal SSIM computation between (B, C, H, W) images.

    Args:
        img1, img2: Images to compare (B, C, H, W).
        window: Gaussian window for local statistics.
        window_size: Size of the Gaussian window.
        channel: Number of channels.
        size_average: If True, return a scalar mean over spatial dims.

    Returns:
        SSIM value(s) in [0, 1] (1 = identical).
    """
    padding = window_size // 2
    
    # Local means
    mu1 = F.conv2d(img1, window, padding=padding, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padding, groups=channel)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    # Local variances and covariance
    sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channel) - mu1_mu2
    
    # SSIM constants (from original paper)
    # C1 = (K1 * L)^2 where K1=0.01, L=1 for normalized images
    # C2 = (K2 * L)^2 where K2=0.03, L=1 for normalized images
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # SSIM formula
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    
    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(dim=(1, 2, 3))


class SSIM(nn.Module):
    """Structural Similarity Index in [0, 1] (1 = identical).

    For loss computation, use ``DSSIM = 1 - SSIM``.

    Args:
        window_size: Size of Gaussian window (default 11).
        size_average: If True, return mean over spatial dimensions.
    """
    
    def __init__(self, window_size: int = 11, size_average: bool = True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.register_buffer('window', create_window(window_size, self.channel))
    
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """Compute SSIM between two (B, C, H, W) or (C, H, W) images."""
        if img1.dim() == 3:
            img1 = img1.unsqueeze(0)
        if img2.dim() == 3:
            img2 = img2.unsqueeze(0)
        
        _, channel, _, _ = img1.size()
        
        # Recreate window if channel count changed
        if channel != self.channel or self.window.device != img1.device:
            self.channel = channel
            self.window = create_window(self.window_size, channel).to(img1.device).type_as(img1)
        
        return _compute_ssim_internal(
            img1, img2, self.window, self.window_size, channel, self.size_average
        )


# ============================================================================
# FREQUENCY DOMAIN LOSSES
# ============================================================================

class SpectralLoss(nn.Module):
    """Spectral loss: L1 over (log-)magnitudes after FFT, normalized to ~L1 scale.

    Args:
        log_scale: If True, use log magnitudes (recommended for stability).
        normalize: If True, divide by ``norm_constant`` to match L1 scale.
    """

    def __init__(self, log_scale: bool = True, normalize: bool = True):
        super(SpectralLoss, self).__init__()
        self.log_scale = log_scale
        self.normalize = normalize
        # Approximately log1p(sqrt(H*W)) for 256–512 px images.
        self.norm_constant = 6.0
    
    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Compute spectral loss between (B, C, H, W) or (C, H, W) tensors."""
        pred, gt = validate_inputs(pred, gt, "SpectralLoss")

        # Ortho FFT preserves energy.
        freq_pred = torch.fft.fft2(pred, norm='ortho')
        freq_gt = torch.fft.fft2(gt, norm='ortho')

        mag_pred = torch.abs(freq_pred)
        mag_gt = torch.abs(freq_gt)

        if self.log_scale:
            # log1p handles zero magnitudes gracefully.
            mag_pred = torch.log1p(mag_pred)
            mag_gt = torch.log1p(mag_gt)

        loss = F.l1_loss(mag_pred, mag_gt)
        if self.normalize:
            loss = loss / self.norm_constant
        return loss


class FocalFrequencyLoss(nn.Module):
    """Focal Frequency Loss: emphasizes frequencies with strong GT magnitude.

    Reference: "Focal Frequency Loss for Image Reconstruction and Synthesis" (ICCV 2021).

    Args:
        alpha: Focal weight exponent (higher = focus more on dominant frequencies).
        use_phase: If True, also penalize phase differences.
        phase_weight: Weight of the phase term relative to magnitude.
    """
    
    def __init__(
        self, 
        alpha: float = 1.0,
        use_phase: bool = False,
        phase_weight: float = 0.1
    ):
        super(FocalFrequencyLoss, self).__init__()
        self.alpha = alpha
        self.use_phase = use_phase
        self.phase_weight = phase_weight
        
        # Normalization constant (same reasoning as SpectralLoss)
        self.norm_constant = 6.0
    
    def _compute_focal_weight(self, mag_gt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Focal weight per frequency: higher for stronger GT magnitudes."""
        # Per-image min/max normalization to [0, 1].
        B, C, H, W = mag_gt.shape
        mag_flat = mag_gt.view(B, C, -1)
        mag_min = mag_flat.min(dim=-1, keepdim=True)[0].unsqueeze(-1)
        mag_max = mag_flat.max(dim=-1, keepdim=True)[0].unsqueeze(-1)

        mag_norm = safe_divide(mag_gt - mag_min, mag_max - mag_min, eps)
        weight = torch.pow(mag_norm + eps, self.alpha)
        # Rescale to preserve summed magnitude across elements.
        weight = weight * (weight.numel() / (weight.sum() + eps))
        return weight
    
    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Compute Focal Frequency Loss on (B, C, H, W) or (C, H, W) tensors."""
        pred, gt = validate_inputs(pred, gt, "FocalFrequencyLoss")

        # Centered FFT (zero-frequency at the middle).
        freq_pred = torch.fft.fftshift(torch.fft.fft2(pred, norm='ortho'), dim=(-2, -1))
        freq_gt = torch.fft.fftshift(torch.fft.fft2(gt, norm='ortho'), dim=(-2, -1))

        mag_pred = torch.abs(freq_pred)
        mag_gt = torch.abs(freq_gt)

        focal_weight = self._compute_focal_weight(mag_gt)

        # log1p for better dynamic range across orders of magnitude.
        log_mag_pred = torch.log1p(mag_pred)
        log_mag_gt = torch.log1p(mag_gt)

        mag_diff = torch.abs(log_mag_pred - log_mag_gt)
        loss = (focal_weight * mag_diff).mean()

        if self.use_phase:
            phase_pred = torch.angle(freq_pred)
            phase_gt = torch.angle(freq_gt)
            # Wrap phase difference to [-pi, pi].
            phase_diff = phase_pred - phase_gt
            phase_diff = torch.atan2(torch.sin(phase_diff), torch.cos(phase_diff))
            weighted_phase_loss = (focal_weight * torch.abs(phase_diff)).mean() / np.pi
            loss = loss + self.phase_weight * weighted_phase_loss

        return loss / self.norm_constant

# ============================================================================
# COMBINED ULTRASOUND LOSS
# ============================================================================

class Loss(nn.Module):
    """Combined BIGUS loss: ``L1 + lambda_dssim · DSSIM + lambda_freq · Freq``.

    L1 is always included; DSSIM and the frequency loss are additive
    contributions weighted by their lambdas. When a mask is given, all
    three components compute over the anatomy region only.

    Args:
        cfg: Configuration object with ``lambda_dssim``, ``lambda_freq``,
            ``freq_loss_type`` ('spectral' or 'ffl'), plus FFL-specific
            ``freq_alpha`` / ``freq_use_phase``.
        mask: Optional ``[H, W]`` bool tensor (True = anatomy).
    """

    def __init__(self, cfg=None, mask=None):
        super().__init__()
        self.cfg = cfg

        self.lambda_dssim = getattr(cfg, 'lambda_dssim', 0.1) if cfg else 0.1
        self.lambda_freq = getattr(cfg, 'lambda_freq', 0.0) if cfg else 0.0

        # mask: [H, W] bool tensor — True = anatomy, False = sector boundary.
        self._mask = None
        self._mask_bbox = None  # (y_min, y_max, x_min, x_max) tight crop for SSIM
        self._mask_count = None  # number of True pixels (for efficient averaging)
        if mask is not None:
            self._mask = mask.bool()
            ys, xs = torch.where(self._mask)
            if len(ys) > 0:
                self._mask_bbox = (ys.min().item(), ys.max().item() + 1,
                                   xs.min().item(), xs.max().item() + 1)
            self._mask_count = self._mask.sum().item()
            print(f"[Loss] Mask-aware mode: {self._mask_count:,}/{self._mask.numel():,} pixels "
                  f"({self._mask_count/self._mask.numel()*100:.1f}% anatomy)")

        self.ssim_module = SSIM(window_size=11, size_average=True)
        self.freq_loss_module = self._init_frequency_loss()
        self._log_config()
    
    def _init_frequency_loss(self) -> Optional[nn.Module]:
        """Initialize the appropriate frequency loss module."""
        if self.lambda_freq <= 0:
            return None
        
        freq_type = getattr(self.cfg, 'freq_loss_type', 'spectral') if self.cfg else 'spectral'
        
        if freq_type == 'spectral':
            return SpectralLoss(log_scale=True, normalize=True)
        
        elif freq_type == 'ffl':
            alpha = getattr(self.cfg, 'freq_alpha', 1.0) if self.cfg else 1.0
            use_phase = getattr(self.cfg, 'freq_use_phase', False) if self.cfg else False
            return FocalFrequencyLoss(alpha=alpha, use_phase=use_phase)
        
        else:
            print(f"[Loss] Warning: Unknown freq_loss_type '{freq_type}', using 'spectral'")
            return SpectralLoss(log_scale=True, normalize=True)
    
    def _log_config(self):
        """Log the loss configuration."""
        print(f"[Loss] Configuration:")
        print(f"  - L1 Loss: Always ON (base loss)")
        print(f"  - SSIM Loss: lambda_dssim = {self.lambda_dssim}")
        if self.lambda_freq > 0:
            freq_type = getattr(self.cfg, 'freq_loss_type', 'spectral') if self.cfg else 'spectral'
            print(f"  - Frequency Loss: lambda_freq = {self.lambda_freq}, type = {freq_type}")
        else:
            print(f"  - Frequency Loss: DISABLED")
        print(f"  - Formula: loss = L1 + {self.lambda_dssim}*DSSIM + {self.lambda_freq}*Freq")
    
    def forward(
        self, 
        pred: torch.Tensor, 
        gt: torch.Tensor,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the combined loss.
        
        Args:
            pred: Predicted/rendered image (B, C, H, W) or (C, H, W)
            gt: Ground truth image (B, C, H, W) or (C, H, W)
            **kwargs: Additional arguments (ignored, for compatibility)
            
        Returns:
            Dictionary with:
                - 'loss': Total weighted loss (for backprop)
                - 'loss_l1': Raw L1 loss value (unweighted)
                - 'loss_dssim': Raw DSSIM value (unweighted)
                - 'loss_freq': Raw frequency loss value (unweighted)
                - 'loss_l1_weighted': L1 contribution to total
                - 'loss_dssim_weighted': DSSIM contribution to total
                - 'loss_freq_weighted': Freq contribution to total
        """
        # NaN/Inf in pred or gt: let validate_inputs raise so the run
        # fails loudly rather than continuing with a zero-gradient noop.
        pred, gt = validate_inputs(pred, gt, "Loss")
        
        # ── Mask-aware loss computation ──
        # When a mask is set, each component computes over the anatomy
        # region only (no L1 dilution, no SSIM window leakage, no FFL ringing).

        if self._mask is not None:
            # Ensure mask is on the same device (lazy transfer, cached after first call)
            mask_dev = self._mask.to(pred.device)
            
            # --- L1: average only over masked pixels ---
            diff = torch.abs(pred - gt)
            # mask_dev is [H,W], pred is [B,C,H,W] — broadcast
            mask_4d = mask_dev.unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]
            masked_diff = diff * mask_4d
            loss_l1 = masked_diff.sum() / (self._mask_count + 1e-8)
            
            # --- SSIM: crop to the tight bounding box of the mask ---
            if self.lambda_dssim > 0 and self._mask_bbox is not None:
                y0, y1, x0, x1 = self._mask_bbox
                pred_crop = pred[:, :, y0:y1, x0:x1]
                gt_crop = gt[:, :, y0:y1, x0:x1]
                # Also crop the mask and apply it to zero out non-anatomy within bbox
                mask_crop = mask_4d[:, :, y0:y1, x0:x1]
                pred_masked = pred_crop * mask_crop
                gt_masked = gt_crop * mask_crop
                ssim_value = self.ssim_module(pred_masked, gt_masked)
                loss_dssim = 1.0 - ssim_value
            elif self.lambda_dssim > 0:
                ssim_value = self.ssim_module(pred, gt)
                loss_dssim = 1.0 - ssim_value
            else:
                loss_dssim = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            
            # --- FFL: apply mask before FFT to eliminate spectral ringing ---
            if self.lambda_freq > 0 and self.freq_loss_module is not None:
                pred_for_freq = pred * mask_4d
                gt_for_freq = gt * mask_4d
                loss_freq = self.freq_loss_module(pred_for_freq, gt_for_freq)
            else:
                loss_freq = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        else:
            # No mask — original behavior
            # 1. L1 Loss (always computed)
            loss_l1 = l1_loss(pred, gt)
                   
            # 2. SSIM Loss (DSSIM = 1 - SSIM)
            if self.lambda_dssim > 0:
                ssim_value = self.ssim_module(pred, gt)
                loss_dssim = 1.0 - ssim_value
            else:
                loss_dssim = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            
            # 3. Frequency Loss
            if self.lambda_freq > 0 and self.freq_loss_module is not None:
                loss_freq = self.freq_loss_module(pred, gt)
            else:
                loss_freq = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        
        # Compute weighted contributions
        loss_l1_weighted = loss_l1  # Weight is implicitly 1.0
        loss_dssim_weighted = self.lambda_dssim * loss_dssim
        loss_freq_weighted = self.lambda_freq * loss_freq
        
        # Total loss (ADDITIVE, not subtractive!)
        total_loss = loss_l1_weighted + loss_dssim_weighted + loss_freq_weighted
        
        # NaN in total_loss means a downstream component introduced it
        # (inputs were validated above). Raise loudly so the run halts
        # rather than letting a silently-degraded loss compound across steps.
        if torch.isnan(total_loss):
            raise ValueError(
                f"[Loss] NaN in total loss — "
                f"L1={loss_l1.item()}, DSSIM={loss_dssim.item()}, "
                f"Freq={loss_freq.item()}"
            )
        
        return {
            'loss': total_loss,
            # Raw (unweighted) values for logging
            'loss_l1': loss_l1,
            'loss_dssim': loss_dssim,
            'loss_freq': loss_freq,
            # Weighted contributions for debugging
            'loss_l1_weighted': loss_l1_weighted,
            'loss_dssim_weighted': loss_dssim_weighted,
            'loss_freq_weighted': loss_freq_weighted,
        }
