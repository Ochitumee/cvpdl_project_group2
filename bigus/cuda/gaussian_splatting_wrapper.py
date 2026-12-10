"""Signed BIG-R CUDA Gaussian-splatting wrapper.

PyTorch autograd bridge for the Signed BIG-R kernels in
``gaussian_splatting.cu``. The kernels return the signed scattering field

    S(p) = Σ_i r_i · κ₀_i · Φ_2D(p, i)

and Python applies the ReLU gate + Beer-Lambert saturation downstream:

    ĉ(p) = 1 − exp(−γ · ReLU(S(p))).

This module compiles the CUDA extension on first import (~1–2 min), caches
it, and exposes two surfaces:

* :class:`BIGRFunction` — :class:`torch.autograd.Function` with forward and
  backward pointing at the CUDA entry points.
* :func:`bigr_evaluate` — thin functional wrapper around
  :meth:`BIGRFunction.apply`. Defaults match the canonical config in
  :class:`arguments.GeneralParams`; production callers pass everything
  explicitly.

Per-render diagnostics (active-Gaussian count, per-Gaussian error
attribution used by EA-D) are written to the module-level dicts
:data:`_last_forward_stats` and :data:`_last_backward_stats`. They are
informational only and do not participate in autograd.

Example::

    from cuda.gaussian_splatting_wrapper import bigr_evaluate

    S_map = bigr_evaluate(
        means=gaussian_centers,
        quaternions=rotations,
        scales=log_scales,
        reflectivities=reflectivities,
        W2P=world_to_probe_matrix,
        sigma_E=0.5,
        img_W=640, img_H=480,
    )
"""

from pathlib import Path

import torch
from torch.utils.cpp_extension import load

# Module-level cache for compiled CUDA extension
_gaussian_splatting_cuda = None
_compilation_attempted = False

# ── Side-channel diagnostics ──
# Populated by BIGRFunction.forward / backward each call. Read by Renderer
# and GaussianModel for EA-D selection and per-render diagnostics. Does NOT
# participate in autograd — purely informational.
#
# _last_forward_stats keys:
#   'M_total'         — int, total Gaussians passed in
#   'M_active'        — int, Gaussians that survived Phase 1 culling
#   'active_indices'  — int32 tensor of surviving indices, shape (M_active,)
#
# _last_backward_stats keys:
#   'error_attrib'    — detached float tensor (M_total,), per-Gaussian
#                       Σ|∂L/∂S| · Φ used by EA-D for primitive selection.
_last_forward_stats = {}
_last_backward_stats = {}


def _get_cuda_module():
    """
    Load or compile the CUDA extension using JIT compilation.
    
    First run compiles the kernel (~1-2 minutes), subsequent runs load
    from cache (~1 second).
    
    Returns:
        Compiled CUDA module with bigr_forward_cuda / bigr_backward_cuda
    """
    global _gaussian_splatting_cuda, _compilation_attempted
    
    if _gaussian_splatting_cuda is not None:
        return _gaussian_splatting_cuda
    
    if _compilation_attempted:
        raise RuntimeError("CUDA extension compilation failed previously")
    
    _compilation_attempted = True
    
    try:
        cuda_dir = Path(__file__).parent
        cuda_source = cuda_dir / 'gaussian_splatting.cu'

        if not cuda_source.exists():
            raise FileNotFoundError(f"CUDA source not found: {cuda_source}")

        # Pin TORCH_CUDA_ARCH_LIST to match the -arch cflag below (keep both
        # in lockstep when retargeting) to silence PyTorch's "all archs" warning.
        # Auto-detect the GPU architecture (e.g. RTX 5060 = sm_120, V100 = sm_70).
        # Override with BIGUS_CUDA_ARCH=86 (etc.) if needed.
        import os
        arch = os.environ.get('BIGUS_CUDA_ARCH')
        if not arch:
            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f"{arch[:-1]}.{arch[-1]}")

        # CUDA 13 + MSVC needs the standard-conforming preprocessor on Windows.
        win_flags = ['-Xcompiler', '/Zc:preprocessor'] if os.name == 'nt' else []

        print(f"[CUDA] Compiling Signed BIG-R kernel from {cuda_source} for sm_{arch}")
        print("[CUDA] First compilation takes 1-2 minutes, subsequent loads are instant")

        _gaussian_splatting_cuda = load(
            name=f'gaussian_splatting_cuda_sm{arch}',
            sources=[str(cuda_source)],
            extra_cuda_cflags=[
                '-O3',
                f'-arch=sm_{arch}',
                *win_flags,
                '--use_fast_math',
                '--expt-relaxed-constexpr',
            ],
            verbose=False
        )
        
        print("[CUDA] ✓ Kernel compiled successfully")
        return _gaussian_splatting_cuda
        
    except Exception as e:
        print(f"[CUDA] ✗ Compilation failed: {e}")
        raise RuntimeError(f"Failed to compile CUDA extension: {e}")


class BIGRFunction(torch.autograd.Function):
    """
    Signed BIG-R autograd function.
    
    Each Gaussian has a signed reflectivity r_i.
    CUDA forward returns S — the signed scattering field.
    Python applies ReLU + Beer-Lambert externally.
    """
    
    @staticmethod
    def forward(ctx, means, quaternions, scales, reflectivities,
                W2P, lambda_E, img_W, img_H, kappa_min,
                min_contribution, chi2_2d_thresh):
        """
        Signed BIG-R two-phase forward pass.
        
        Args:
            means: [M, 3] Gaussian centers in world space
            quaternions: [M, 4] rotation quaternions [w, x, y, z]
            scales: [M, 3] log-space scales
            reflectivities: [M] or [M,1] signed reflectivity values
            W2P: [4, 4] world-to-probe transform
            lambda_E: float - beam precision 1/sigma_E^2
            img_W, img_H: int - image dimensions
            kappa_min: float - minimum elevation decay for culling
            min_contribution: float - minimum splatting contribution threshold
            chi2_2d_thresh: float - chi2 threshold for 2D bounding boxes
        
        Returns:
            S: [H*W] tensor — signed scattering field
        """
        means = means.contiguous().float()
        quaternions = quaternions.contiguous().float()
        scales = scales.contiguous().float()

        # Save original shape before flattening (model may store [M,1])
        reflectivities_orig_shape = reflectivities.shape
        reflectivities = reflectivities.reshape(-1).contiguous().float()
        W2P = W2P.contiguous().float()
        
        cuda_module = _get_cuda_module()
        S, precomp_buf, active_indices = \
            cuda_module.bigr_forward_cuda(
                means, quaternions, scales, reflectivities,
                W2P, lambda_E, img_W, img_H, kappa_min,
                min_contribution, chi2_2d_thresh
            )

        # Side-channel diagnostics (no autograd interference)
        _last_forward_stats['M_active'] = active_indices.size(0)
        _last_forward_stats['M_total'] = means.size(0)
        _last_forward_stats['active_indices'] = active_indices

        # Save for backward
        ctx.save_for_backward(means, quaternions, scales, reflectivities,
                              W2P, precomp_buf, active_indices)
        ctx.lambda_E = lambda_E
        ctx.img_W = img_W
        ctx.img_H = img_H
        ctx.kappa_min = kappa_min
        ctx.min_contribution = min_contribution
        ctx.chi2_2d_thresh = chi2_2d_thresh
        ctx.reflectivities_orig_shape = reflectivities_orig_shape
        
        return S
    
    @staticmethod
    def backward(ctx, grad_S):
        """
        Signed BIG-R backward pass.
        
        Receives gradient for S (from ReLU gate and downstream Beer-Lambert + loss).
        
        Returns gradients for: means, quaternions, scales, reflectivities,
        and None for non-learnable args.
        
        Side-channel: populates _last_backward_stats with per-Gaussian error
        attribution (|grad_S| * Phi summed over pixels) for EA-D selection.
        """
        (means, quaternions, scales, reflectivities,
         W2P, precomp_buf, active_indices) = ctx.saved_tensors
        lambda_E = ctx.lambda_E
        img_W = ctx.img_W
        min_contribution = ctx.min_contribution

        grad_S = grad_S.contiguous().float()

        cuda_module = _get_cuda_module()
        dL_dmeans, dL_dquaternions, dL_dscales, dL_dreflectivities, dL_derror_attrib = \
            cuda_module.bigr_backward_cuda(
                precomp_buf, active_indices,
                grad_S,
                means.size(0),  # M_total
                img_W,
                lambda_E,
                min_contribution
            )

        # Side-channel: expose per-Gaussian error attribution for EA-D
        # This is NOT a gradient — it's an informational signal read by
        # add_densification_stats() after each backward call.
        _last_backward_stats['error_attrib'] = dL_derror_attrib.detach()

        # Reshape grads to match original input shapes
        dL_dreflectivities = dL_dreflectivities.reshape(ctx.reflectivities_orig_shape)

        # Return gradients matching forward signature:
        # means, quaternions, scales, reflectivities,
        # W2P, lambda_E, img_W, img_H, kappa_min, min_contribution, chi2_2d_thresh
        return (dL_dmeans, dL_dquaternions, dL_dscales,
                dL_dreflectivities,
                None, None, None, None, None, None, None)


def bigr_evaluate(
    means: torch.Tensor,
    quaternions: torch.Tensor,
    scales: torch.Tensor,
    reflectivities: torch.Tensor,
    W2P: torch.Tensor,
    sigma_E: float = 0.5,
    img_W: int = 640,
    img_H: int = 480,
    kappa_min: float = 1e-4,
    min_contribution: float = 1e-10,
    chi2_2d_thresh: float = 5.991,
) -> torch.Tensor:
    """Signed BIG-R: beam-integrated Gaussian rendering with signed accumulation.

    Two-phase CUDA rendering that returns the signed scattering field
    ``S(p)``. The caller applies ``ĉ = 1 − exp(−γ · ReLU(S))`` in Python for
    the final intensity. Defaults reproduce the canonical BIGUS config
    (:class:`arguments.GeneralParams`); production callers pass every
    knob explicitly.

    Args:
        means: ``[M, 3]`` Gaussian centers in world space.
        quaternions: ``[M, 4]`` rotation quaternions [w, x, y, z].
        scales: ``[M, 3]`` scale parameters (log space).
        reflectivities: ``[M]`` or ``[M, 1]`` signed reflectivity values.
        W2P: ``[4, 4]`` world-to-probe transformation matrix.
        sigma_E: elevation beam half-width at 1/e (mm).
        img_W, img_H: output image dimensions.
        kappa_min: minimum elevation decay for Phase 1 culling.
        min_contribution: per-pixel splatting cutoff in Phase 2.
        chi2_2d_thresh: χ² threshold for the 2D bounding box.

    Returns:
        ``S_map`` — flat ``[img_H * img_W]`` signed scattering field. Apply
        ``1 − exp(−γ · ReLU(S_map))`` for the final intensity.
    """
    lambda_E = 1.0 / (sigma_E * sigma_E)
    return BIGRFunction.apply(
        means, quaternions, scales, reflectivities,
        W2P, lambda_E, img_W, img_H, kappa_min,
        min_contribution, chi2_2d_thresh,
    )


__all__ = ['bigr_evaluate', '_last_forward_stats', '_last_backward_stats']
