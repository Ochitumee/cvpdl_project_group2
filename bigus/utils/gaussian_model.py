"""Gaussian model state, EA-D densification, and Adam optimizer management.

:class:`GaussianModel` owns the per-Gaussian parameters (xyz, quaternion,
log-scale, signed reflectivity), the fixed scalar γ, the densification
accumulators consumed by EA-D, and the optimizer setup. Rendering is
delegated to :func:`cuda.gaussian_splatting_wrapper.bigr_evaluate`.
"""

import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the CUDA-accelerated signed BIG-R evaluator.
try:
    from cuda.gaussian_splatting_wrapper import bigr_evaluate, _last_backward_stats
    CUDA_AVAILABLE = True
except Exception as e:
    CUDA_AVAILABLE = False
    _last_backward_stats = {}
    print(f"[BIGUS] CUDA kernel unavailable: {e}")


# ───────────────────────── Geometry helpers ─────────────────────────

def _normalize_quaternion(q: torch.Tensor) -> torch.Tensor:
    """Unit-normalize a quaternion with a numerical-stability epsilon."""
    norm = torch.norm(q, dim=-1, keepdim=True) + 1e-7
    return q / norm


def _quat_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert **unit** quaternions [w, x, y, z] of shape (N, 4) to (N, 3, 3)
    rotation matrices. The caller is responsible for normalization.
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=1)  # (N, 3, 3)


def _build_inverse_covariance(quaternion: torch.Tensor, scale: torch.Tensor,
                              beta: float = 1e-6):
    """Build the inverse covariance Λ = R S⁻² Rᵀ and return ``(Λ, R, S)``.

    Uses ``(R S⁻¹)(R S⁻¹)ᵀ`` to avoid an explicit matrix inversion.

    Args:
        quaternion: (N, 4) quaternions [w, x, y, z] (not required to be unit).
        scale: (N, 3) per-axis log-scales.
        beta: regularizer added to the real-space scale for stability.

    Returns:
        (inv_cov, R, S): each (N, 3, 3) on the input's device.
    """
    N = quaternion.shape[0]
    device, dtype = quaternion.device, quaternion.dtype

    q_norm = _normalize_quaternion(quaternion)
    R = _quat_to_rotation_matrix(q_norm)

    scale_pos = torch.exp(scale) + beta            # real-space scale
    scale_pos = torch.clamp(scale_pos, min=1e-4)   # avoid div-by-zero
    inv_scale = 1.0 / scale_pos

    S_inv = torch.zeros(N, 3, 3, device=device, dtype=dtype)
    S_inv[:, 0, 0] = inv_scale[:, 0]
    S_inv[:, 1, 1] = inv_scale[:, 1]
    S_inv[:, 2, 2] = inv_scale[:, 2]

    # Σ⁻¹ = (R S S Rᵀ)⁻¹ = R S⁻² Rᵀ = (R S⁻¹)(R S⁻¹)ᵀ
    RSinv = torch.bmm(R, S_inv)
    inv_cov = torch.bmm(RSinv, RSinv.transpose(1, 2))

    S = torch.zeros(N, 3, 3, device=device, dtype=dtype)
    S[:, 0, 0] = scale_pos[:, 0]
    S[:, 1, 1] = scale_pos[:, 1]
    S[:, 2, 2] = scale_pos[:, 2]

    return inv_cov, R, S


class GaussianModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self._buffers = {}  # Non-learnable buffers (like nn.Module.register_buffer).

        # Global γ (c_scale): FIXED scalar, never learned. Set analytically via
        # set_c_scale() once the masked mean GT intensity is known. Until then,
        # use the fallback so the model is well-defined at construction time.
        c_scale_fallback = getattr(cfg, 'c_scale_fallback', 0.132)
        self._c_scale = torch.tensor([c_scale_fallback], device='cuda')

        self.setup_functions()

    def setup_functions(self):
        """Expose the covariance activation under its historical name."""
        self.covACT = _build_inverse_covariance
    
    def register_buffer(self, name, tensor):
        """Register a non-learnable buffer (similar to nn.Module.register_buffer)"""
        self._buffers[name] = tensor
        setattr(self, name, tensor)
            
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_reflectivity(self):
        """Raw signed reflectivity — no activation."""
        return self._reflectivity
    
    @property
    def get_invSigmas(self):
        invSigma, _, _ = self.covACT(self._quaternion, self._scale)
        return invSigma
    
    def create_from_pcd(self, pcd, colors):
        """Initialize Gaussian parameters from a seed point cloud.

        Args:
            pcd: (N, 3) world-space point coordinates.
            colors: (N, 3) RGB or (N,) grayscale intensities (only the first
                channel is used).
        """
        fused_point_cloud = pcd.float().cuda() if not pcd.is_cuda else pcd.float()

        if len(colors.shape) == 2:
            fused_intensity = colors[:, 0]
        else:
            fused_intensity = colors
        fused_intensity = fused_intensity.float().cuda() if not fused_intensity.is_cuda else fused_intensity.float()

        N = fused_point_cloud.shape[0]

        # Identity quaternion [w=1, x=0, y=0, z=0].
        quaternions = torch.zeros(N, 4, device="cuda")
        quaternions[:, 0] = 1.0

        if self.cfg.adaptive_scale_init and N > self.cfg.scale_nn_k:
            print(f"Computing adaptive scales from {self.cfg.scale_nn_k}-NN distances...")
            scales = self._compute_adaptive_scales(fused_point_cloud)
        else:
            scales = torch.zeros(N, 3, device="cuda")
            scales[:, 0] = torch.log(torch.tensor(self.cfg.init_sx))  # log(sx) — lateral
            scales[:, 1] = torch.log(torch.tensor(self.cfg.init_sy))  # log(sy) — axial
            scales[:, 2] = torch.log(torch.tensor(self.cfg.init_sz))  # log(sz) — elevation

        # Signed reflectivity initialised from pixel intensity; no activation.
        r_init_scale = getattr(self.cfg, 'reflectivity_init_scale', 1.0)
        clamped_intensity = torch.clamp(fused_intensity, 0.001, 10.0)
        reflectivities = (r_init_scale * clamped_intensity).unsqueeze(-1)  # [N, 1]

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._reflectivity = nn.Parameter(reflectivities.requires_grad_(True))
        self._quaternion = nn.Parameter(quaternions.requires_grad_(True))
        self._scale = nn.Parameter(scales.requires_grad_(True))

        # ──── EA-D accumulators (tracking tensors, not optimised) ────
        if self.cfg.enable_densification:
            self.xyz_gradient_accum = torch.zeros((N, 1), device="cuda")      # |∇L/∂xyz| (diagnostic)
            self.xyz_gradient_dir_accum = torch.zeros((N, 3), device="cuda")  # ∇L/∂xyz   (placement)
            self.error_attribution_accum = torch.zeros((N, 1), device="cuda") # Σ|grad_S|·Φ (selection)
            self.denom = torch.zeros((N, 1), device="cuda")                   # observation count
            self.birth_epoch = torch.full((N,), -1, device="cuda", dtype=torch.long)  # -1 = original
        else:
            self.xyz_gradient_accum = None
            self.xyz_gradient_dir_accum = None
            self.error_attribution_accum = None
            self.denom = None
            self.birth_epoch = None

        print(f"GaussianModel initialized with {N} Gaussians")
    
    def _compute_adaptive_scales(self, points):
        """Per-Gaussian log-space scales from k-NN distances (sparse → larger, dense → smaller)."""
        N = points.shape[0]
        k = self.cfg.scale_nn_k
        
        # Memory-efficient chunked k-NN computation
        # Chunk both query and reference points to avoid OOM
        query_chunk_size = min(2048, N)
        # Limit ref chunk to avoid allocating huge intermediate tensors
        ref_chunk_size = min(50000, N)
        
        distances_to_knn = torch.zeros(N, device=points.device)
        
        for i in range(0, N, query_chunk_size):
            end_i = min(i + query_chunk_size, N)
            chunk = points[i:end_i]  # (query_chunk_size, 3)
            chunk_len = end_i - i
            
            # Collect top-k+1 across all reference chunks
            topk_dists = torch.full((chunk_len, k + 1), float('inf'), device=points.device)
            
            for j in range(0, N, ref_chunk_size):
                end_j = min(j + ref_chunk_size, N)
                ref = points[j:end_j]  # (ref_chunk_size, 3)
                
                # Compute distances for this chunk pair
                dists = torch.cdist(chunk, ref, p=2)  # (query_chunk_size, ref_chunk_size)
                
                # Merge with current top-k+1
                combined = torch.cat([topk_dists, dists], dim=1)
                topk_dists, _ = torch.topk(combined, k + 1, largest=False, dim=1)
                
                del dists, combined
            
            # Average distance to k nearest neighbors (excluding self at dist=0)
            avg_dist = topk_dists[:, 1:].mean(dim=1)
            distances_to_knn[i:end_i] = avg_dist
            del topk_dists
        
        # Scale is proportional to average distance to neighbors
        base_scale = distances_to_knn * self.cfg.scale_nn_multiplier
        
        # Apply per-axis limits
        # For anisotropic initialization, we use the base_scale but clamp per axis
        scales = torch.zeros(N, 3, device=points.device)
        
        # X-axis (lateral): clamp to sx limits
        sx_min, sx_max = self.cfg.scale_sx_limits
        scales[:, 0] = torch.log(torch.clamp(base_scale, min=sx_min, max=sx_max))
        
        # Y-axis (axial): clamp to sy limits
        sy_min, sy_max = self.cfg.scale_sy_limits
        scales[:, 1] = torch.log(torch.clamp(base_scale, min=sy_min, max=sy_max))
        
        # Z-axis (elevation): typically larger for slice thickness, use different multiplier
        sz_min, sz_max = self.cfg.scale_sz_limits
        # Z gets 2x the base scale by default (thicker in slice direction)
        scales[:, 2] = torch.log(torch.clamp(base_scale * 2.0, min=sz_min, max=sz_max))
        
        # Print statistics
        print(f"  Adaptive scale stats (real space):")
        print(f"    sx: min={torch.exp(scales[:, 0]).min().item():.3f}, "
              f"max={torch.exp(scales[:, 0]).max().item():.3f}, "
              f"mean={torch.exp(scales[:, 0]).mean().item():.3f}")
        print(f"    sy: min={torch.exp(scales[:, 1]).min().item():.3f}, "
              f"max={torch.exp(scales[:, 1]).max().item():.3f}, "
              f"mean={torch.exp(scales[:, 1]).mean().item():.3f}")
        print(f"    sz: min={torch.exp(scales[:, 2]).min().item():.3f}, "
              f"max={torch.exp(scales[:, 2]).max().item():.3f}, "
              f"mean={torch.exp(scales[:, 2]).mean().item():.3f}")
        
        return scales
    
    def set_c_scale(self, mean_gt_intensity):
        """Set γ analytically: ``γ = -ln(1 - mean_GT)`` (paper §2.2)."""
        # Clamp mean_GT away from {0, 1} to avoid log singularities.
        mean_gt = max(min(mean_gt_intensity, 0.99), 0.001)
        gamma = -math.log(1.0 - mean_gt)
        self._c_scale = torch.tensor([gamma], device='cuda')
        print(f"  c_scale (gamma) set analytically: mean_GT={mean_gt:.6f} → gamma*={gamma:.6f}")

    def training_setup(self):
        """Setup optimizer and any training-specific configurations"""
        # Signed accumulation model: 4 core param groups
        # c_scale is NOT optimized — it is a fixed hyperparameter.
        r_lr = getattr(self.cfg, 'reflectivity_lr', 0.01)
        all_params = [
            {'params': [self._xyz], 'lr': self.cfg.xyz_lr, "name": "xyz"},
            {'params': [self._scale], 'lr': self.cfg.scale_lr, "name": "scale"},
            {'params': [self._quaternion], 'lr': self.cfg.quaternion_lr, "name": "quaternion"},
            {'params': [self._reflectivity], 'lr': r_lr, "name": "reflectivity"},
        ]

        self.optimizer = torch.optim.Adam(all_params)

        # Store initial learning rates for decay schedule
        self._initial_lrs = {pg['name']: pg['lr'] for pg in all_params}

    # ==================== Optimizer State Preservation ====================

    def _save_optimizer_state(self):
        """Save Adam optimizer states (exp_avg, exp_avg_sq, step) before densification.
        
        Returns:
            dict mapping param group name -> {exp_avg, exp_avg_sq, step}
            Empty dict if optimizer has no state yet (before first step()).
        """
        if not hasattr(self, 'optimizer') or self.optimizer is None:
            return {}
        saved = {}
        for group in self.optimizer.param_groups:
            name = group['name']
            param = group['params'][0]
            state = self.optimizer.state.get(param, {})
            if 'exp_avg' in state:
                saved[name] = {
                    'exp_avg': state['exp_avg'].clone(),
                    'exp_avg_sq': state['exp_avg_sq'].clone(),
                    'step': state['step'].clone() if torch.is_tensor(state['step']) else torch.tensor(float(state['step'])),
                }
        return saved

    def _init_idx_tracker(self):
        """Initialize index tracker before densification operations.
        
        Creates a per-Gaussian tensor mapping current index -> original index.
        Updated by _concatenate_gaussians and _prune_points during densification.
        """
        self._idx_tracker = torch.arange(self._xyz.shape[0], device="cuda", dtype=torch.long)

    def _restore_optimizer_state(self, saved_states):
        """Restore Adam states after densification using the index tracker.
        
        For surviving/cloned Gaussians (tracker >= 0): copies saved state from original index.
        For new Gaussians like split children (tracker == -1): leaves state as zeros.
        
        Args:
            saved_states: dict from _save_optimizer_state()
        """
        if not saved_states:
            return
        if not hasattr(self, '_idx_tracker') or self._idx_tracker is None:
            return

        idx_tracker = self._idx_tracker

        for group in self.optimizer.param_groups:
            name = group['name']
            param = group['params'][0]

            if name not in saved_states:
                continue

            saved = saved_states[name]
            old_exp_avg = saved['exp_avg']
            old_exp_avg_sq = saved['exp_avg_sq']
            old_step = saved['step']

            # Per-Gaussian params: restore using the index tracker
            new_exp_avg = torch.zeros_like(param.data)
            new_exp_avg_sq = torch.zeros_like(param.data)

            valid = idx_tracker >= 0
            if valid.any():
                old_indices = idx_tracker[valid]
                new_exp_avg[valid] = old_exp_avg[old_indices]
                new_exp_avg_sq[valid] = old_exp_avg_sq[old_indices]

            self.optimizer.state[param] = {
                'step': old_step.clone(),
                'exp_avg': new_exp_avg,
                'exp_avg_sq': new_exp_avg_sq,
            }

        # Clean up tracker
        self._idx_tracker = None

    def update_learning_rate(self, epoch):
        """Exponential LR decay: ``lr(epoch) = lr_final + (lr_init - lr_final) · exp(-epoch / τ)``."""
        if not getattr(self.cfg, 'lr_decay_enabled', False):
            return
        
        tau = getattr(self.cfg, 'lr_decay_tau', 80)
        final_factor = getattr(self.cfg, 'lr_decay_final_factor', 0.01)
        
        decay = math.exp(-epoch / tau)
        
        for param_group in self.optimizer.param_groups:
            name = param_group.get('name', '')
            lr_init = self._initial_lrs.get(name, param_group['lr'])
            lr_final = lr_init * final_factor
            new_lr = lr_final + (lr_init - lr_final) * decay
            param_group['lr'] = new_lr

    # ==================== EA-D: Error-Attributed Densification ====================
    
    def get_scaling(self):
        """Get actual scale values (exponential of log-space parameters)."""
        return torch.exp(self._scale)
    
    def get_scene_extent(self):
        """
        Compute scene extent as the maximum dimension of the Gaussian cloud bounding box.
        Used for scale thresholds in densification decisions.
        """
        xyz = self._xyz.detach()
        bbox_min = xyz.min(dim=0).values
        bbox_max = xyz.max(dim=0).values
        extent = (bbox_max - bbox_min).max().item()
        return max(extent, 1.0)  # Prevent division by zero
    
    def add_densification_stats(self):
        """Accumulate the three EA-D signals after each backward pass.

        Tracked signals (used for densification at scheduled epochs):

        * gradient magnitude ``|∂L/∂xyz|`` (diagnostic; optional depth weighting),
        * raw gradient vector (directional placement of clones/children),
        * per-Gaussian error attribution ``Σ |∂L/∂S| · Φ`` from the CUDA backward
          (selection signal, paper Eq. 14).

        Observations are counted only for Gaussians with non-zero gradient to
        avoid ``denom`` inflation from Phase-1-culled primitives.
        """
        if not self.cfg.enable_densification:
            return
            
        if self._xyz.grad is None:
            return
        
        # Phase-1-culled Gaussians get a zero gradient.
        grad = self._xyz.grad  # [N, 3]
        grad_norm = torch.norm(grad, dim=-1, keepdim=True)  # [N, 1]
        contributing = (grad_norm.squeeze() > 1e-10)  # [N]

        # Depth-aware weighting: prioritise shallow Gaussians (ultrasound
        # resolution degrades with depth).
        if getattr(self.cfg, 'depth_aware_densification', False):
            with torch.no_grad():
                y = self._xyz[:, 1]  # axial (depth) coordinate [N]
                depth_range = (y.max() - y.min()).clamp(min=1e-6)
                normalized_depth = (y - y.min()) / depth_range  # [N] in [0, 1]
                decay_factor = getattr(self.cfg, 'depth_decay_factor', 2.0)
                depth_weight = torch.exp(-decay_factor * normalized_depth).unsqueeze(1)
            grad_norm = grad_norm * depth_weight

        self.xyz_gradient_accum += grad_norm.abs()
        self.xyz_gradient_dir_accum[contributing] += grad[contributing]

        # Error-attribution side-channel from BIGRFunction.backward.
        error_attrib = _last_backward_stats.get('error_attrib', None)
        if error_attrib is not None:
            ea = error_attrib.unsqueeze(-1) if error_attrib.dim() == 1 else error_attrib
            if ea.shape[0] == self.error_attribution_accum.shape[0]:
                self.error_attribution_accum += ea

        self.denom[contributing] += 1
    
    def reset_densification_stats(self):
        """Reset all densification accumulators for a new accumulation period."""
        if not self.cfg.enable_densification:
            return
            
        N = self._xyz.shape[0]
        self.xyz_gradient_accum = torch.zeros((N, 1), device="cuda")
        self.xyz_gradient_dir_accum = torch.zeros((N, 3), device="cuda")
        self.error_attribution_accum = torch.zeros((N, 1), device="cuda")
        self.denom = torch.zeros((N, 1), device="cuda")
    
    def _concatenate_gaussians(self, new_xyz, new_scale, new_quaternion,
                                new_reflectivity, birth_epoch=None):
        """Append new Gaussians (companions/children) to the model.

        New entries get ``idx_tracker = -1`` so the optimizer state restore
        leaves their Adam moments at zero (no prior history).
        """
        n_new = new_xyz.shape[0]

        self._xyz = nn.Parameter(torch.cat([self._xyz.data, new_xyz], dim=0).requires_grad_(True))
        self._scale = nn.Parameter(torch.cat([self._scale.data, new_scale], dim=0).requires_grad_(True))
        self._quaternion = nn.Parameter(torch.cat([self._quaternion.data, new_quaternion], dim=0).requires_grad_(True))
        self._reflectivity = nn.Parameter(torch.cat([self._reflectivity.data, new_reflectivity], dim=0).requires_grad_(True))

        if hasattr(self, '_idx_tracker') and self._idx_tracker is not None:
            new_tracker = torch.full((n_new,), -1, device="cuda", dtype=torch.long)
            self._idx_tracker = torch.cat([self._idx_tracker, new_tracker])

        # Extend densification buffers with zeros for new Gaussians.
        if self.xyz_gradient_accum is not None:
            self.xyz_gradient_accum = torch.cat([
                self.xyz_gradient_accum, 
                torch.zeros((n_new, 1), device="cuda")
            ], dim=0)
            self.denom = torch.cat([
                self.denom, 
                torch.zeros((n_new, 1), device="cuda")
            ], dim=0)
        if self.xyz_gradient_dir_accum is not None:
            self.xyz_gradient_dir_accum = torch.cat([
                self.xyz_gradient_dir_accum,
                torch.zeros((n_new, 3), device="cuda")
            ], dim=0)
        if self.error_attribution_accum is not None:
            self.error_attribution_accum = torch.cat([
                self.error_attribution_accum,
                torch.zeros((n_new, 1), device="cuda")
            ], dim=0)
        
        if self.birth_epoch is not None:
            be = birth_epoch if birth_epoch is not None else -1
            new_birth = torch.full((n_new,), be, device="cuda", dtype=torch.long)
            self.birth_epoch = torch.cat([self.birth_epoch, new_birth])

        if not hasattr(self, '_total_companions_spawned'):
            self._total_companions_spawned = 0
        self._total_companions_spawned += n_new

    def densify_and_clone(self, clone_mask, offset_directions, birth_epoch=None):
        """Add a same-scale companion offset from each masked Gaussian.

        Parent is kept unchanged. Companion starts at ``α · r_parent`` (same
        sign) so it is immediately visible in the scattering field.
        Returns the number of companions added.
        """
        n_selected = clone_mask.sum().item()
        if n_selected == 0:
            return 0

        offset_factor = getattr(self.cfg, 'densify_offset_factor', 0.5)
        clone_r_fraction = getattr(self.cfg, 'clone_r_fraction', 0.1)

        # Offset magnitude = factor × max parent scale.
        parent_scales = self.get_scaling()[clone_mask]   # [K, 3]
        max_scales = parent_scales.max(dim=1).values     # [K]
        offset_mag = offset_factor * max_scales          # [K]
        dirs = offset_directions[clone_mask]             # [K, 3]
        offsets = dirs * offset_mag.unsqueeze(1)         # [K, 3]
        new_xyz = (self._xyz[clone_mask].data + offsets).detach()

        new_scale = self._scale[clone_mask].data.clone()         # same scale as parent
        new_quaternion = self._quaternion[clone_mask].data.clone()  # inherit orientation
        parent_r = self._reflectivity[clone_mask].data.clone()   # [K, 1]
        new_reflectivity = clone_r_fraction * parent_r           # α · r_parent

        self._concatenate_gaussians(new_xyz, new_scale, new_quaternion,
                                     new_reflectivity, birth_epoch=birth_epoch)
        return n_selected
    
    def densify_and_split(self, split_mask, offset_directions, birth_epoch=None):
        """Replace each masked parent with two half-scale children at ±offset.

        Net population change: +1 per split (remove 1, add 2). Children inherit
        the parent's full reflectivity, so they are immediately functional.
        Returns the number of parents requested for splitting.
        """
        n_selected = split_mask.sum().item()
        if n_selected == 0:
            return 0

        offset_factor = getattr(self.cfg, 'densify_offset_factor', 0.5)
        scale_reduction = getattr(self.cfg, 'split_scale_reduction', 0.693)  # log(2)

        parent_xyz = self._xyz[split_mask].data           # [K, 3]
        parent_scale = self._scale[split_mask].data        # [K, 3]
        parent_quat = self._quaternion[split_mask].data    # [K, 4]
        parent_r = self._reflectivity[split_mask].data     # [K, 1]

        parent_scales_exp = self.get_scaling()[split_mask]  # [K, 3]
        max_scales = parent_scales_exp.max(dim=1).values    # [K]
        offset_mag = offset_factor * max_scales             # [K]
        dirs = offset_directions[split_mask]                # [K, 3]
        offsets = dirs * offset_mag.unsqueeze(1)            # [K, 3]

        child1_xyz = (parent_xyz + offsets).detach()
        child2_xyz = (parent_xyz - offsets).detach()
        new_xyz = torch.cat([child1_xyz, child2_xyz], dim=0)         # [2K, 3]

        # Both children at half-scale (log s - log 2).
        child_scale = parent_scale.clone() - scale_reduction
        new_scale = torch.cat([child_scale, child_scale.clone()], dim=0)
        new_quaternion = torch.cat([parent_quat.clone(), parent_quat.clone()], dim=0)
        new_reflectivity = torch.cat([parent_r.clone(), parent_r.clone()], dim=0)

        # Remove parents BEFORE adding children. If _prune_points' safety guard
        # blocked some removals (min_gaussians floor), the surviving parents are
        # re-evaluated next cycle; all children are still added.
        n_before_prune = self._xyz.shape[0]
        self._prune_points(split_mask)
        n_actually_removed = n_before_prune - self._xyz.shape[0]
        if n_actually_removed < n_selected:
            print(f"  EA-D | Split: {n_selected} requested, {n_actually_removed} parents actually removed")

        self._concatenate_gaussians(new_xyz, new_scale, new_quaternion,
                                     new_reflectivity, birth_epoch=birth_epoch)
        return n_selected
    
    def _prune_points(self, prune_mask):
        """Remove the Gaussians selected by ``prune_mask`` (True = remove).

        Honours ``cfg.min_gaussians`` by keeping the highest-|r| candidates if
        a full prune would dip below the floor.
        """
        keep_mask = ~prune_mask
        n_keep = keep_mask.sum().item()

        if n_keep == 0:
            print("Warning: Attempted to prune ALL Gaussians - aborting prune")
            return

        if n_keep < self.cfg.min_gaussians:
            print(f"Warning: Pruning would leave {n_keep} Gaussians, below min {self.cfg.min_gaussians}")
            n_to_prune = prune_mask.sum().item()
            n_allowed = max(0, self._xyz.shape[0] - self.cfg.min_gaussians)
            if n_allowed == 0:
                return
            # Keep only the n_allowed lowest-|r| candidates.
            if n_allowed < n_to_prune:
                r_mag = torch.abs(self._reflectivity).squeeze()
                prune_candidates = prune_mask.clone()
                candidate_indices = torch.where(prune_candidates)[0]
                candidate_r_mag = r_mag[candidate_indices]
                _, sorted_indices = candidate_r_mag.sort()
                keep_from_candidates = sorted_indices[n_allowed:]
                prune_mask[candidate_indices[keep_from_candidates]] = False
                keep_mask = ~prune_mask

        self._xyz = nn.Parameter(self._xyz.data[keep_mask].requires_grad_(True))
        self._scale = nn.Parameter(self._scale.data[keep_mask].requires_grad_(True))
        self._quaternion = nn.Parameter(self._quaternion.data[keep_mask].requires_grad_(True))
        self._reflectivity = nn.Parameter(self._reflectivity.data[keep_mask].requires_grad_(True))

        if hasattr(self, '_idx_tracker') and self._idx_tracker is not None:
            self._idx_tracker = self._idx_tracker[keep_mask]

        if self.xyz_gradient_accum is not None:
            self.xyz_gradient_accum = self.xyz_gradient_accum[keep_mask]
            self.denom = self.denom[keep_mask]
        if self.xyz_gradient_dir_accum is not None:
            self.xyz_gradient_dir_accum = self.xyz_gradient_dir_accum[keep_mask]
        if self.error_attribution_accum is not None:
            self.error_attribution_accum = self.error_attribution_accum[keep_mask]
        if self.birth_epoch is not None:
            self.birth_epoch = self.birth_epoch[keep_mask]
    
    def _get_major_axis(self, quaternions, scales):
        """
        Get the direction of the largest scale for each Gaussian.
        Used as fallback placement direction when gradient direction is ambiguous.
        
        Args:
            quaternions: [K, 4] quaternions (w, x, y, z)
            scales: [K, 3] actual (not log) scales
            
        Returns:
            major_axes: [K, 3] unit vectors along the largest scale axis
        """
        # Find which axis (0, 1, 2) has the largest scale
        major_idx = scales.argmax(dim=-1)  # [K]

        # Rotation matrices from quaternions (normalize first, then convert).
        rot = _quat_to_rotation_matrix(F.normalize(quaternions, dim=-1))  # [K, 3, 3]

        # Extract the column corresponding to the major axis
        K = quaternions.shape[0]
        major_axes = rot[torch.arange(K, device=rot.device), :, major_idx]  # [K, 3]
        
        return F.normalize(major_axes, dim=-1)
    
    def _compute_mortality_stats(self, current_epoch):
        """
        Compute companion mortality statistics from the birth_epoch tensor.
        
        Tracks: total companions ever spawned (cumulative), currently alive,
        survival rate, and age distribution of living companions.
        
        Args:
            current_epoch: current epoch number
            
        Returns:
            dict with mortality statistics
        """
        if self.birth_epoch is None:
            return {}
        
        # Companions have birth_epoch >= 0; originals have birth_epoch == -1
        companion_mask = (self.birth_epoch >= 0)
        n_companions = companion_mask.sum().item()
        n_total = self.birth_epoch.shape[0]
        n_originals = n_total - n_companions
        
        stats = {
            'n_total': n_total,
            'n_originals': n_originals,
            'n_companions': n_companions,
        }
        
        if n_companions > 0:
            ages = current_epoch - self.birth_epoch[companion_mask].float()
            stats['companion_age_mean'] = ages.mean().item()
            stats['companion_age_min'] = ages.min().item()
            stats['companion_age_max'] = ages.max().item()
            
            # Survival rate: fraction of companions that survived pruning
            # Computed as companions_alive / (companions_alive + cumulative_pruned)
            # We track cumulative spawned via _total_companions_spawned
            total_spawned = getattr(self, '_total_companions_spawned', n_companions)
            stats['total_spawned'] = total_spawned
            stats['survival_rate'] = n_companions / max(total_spawned, 1)
        else:
            stats['survival_rate'] = 0.0
            stats['total_spawned'] = getattr(self, '_total_companions_spawned', 0)
        
        return stats
    
    def densify_and_prune(self, epoch, scene_extent):
        """Run one EA-D cycle: prune → clone → split.

        Pruning runs *before* clone/split to avoid pruning newborn companions
        in the same cycle they were spawned; age-gating then protects last
        cycle's companions for one more interval.

        Selection signal: ``error_score = error_attribution_accum / denom``
        (per-Gaussian error attribution, paper Eq. 14).
        Placement signal: ``offset = -normalize(xyz_gradient_dir_accum / denom)``.

        Schedule: clone/split run in ``[densify_from_epoch, densify_until_epoch]``;
        prune runs in ``[densify_from_epoch, prune_until_epoch]``.

        Args:
            epoch: current epoch (1-indexed).
            scene_extent: bounding-box extent (unused; kept for API compat).
        """
        if not self.cfg.enable_densification:
            return {}
        
        max_gaussians = self.cfg.max_gaussians
        n_before = self._xyz.shape[0]
        
        # Counters
        n_cloned = 0
        n_split = 0
        n_parents_removed = 0
        n_children_added = 0
        n_pruned = 0
        n_pruned_low_r = 0
        n_pruned_never_active = 0
        n_capped = 0
        
        # Threshold values for diagnostics
        _thresh_error = None
        _thresh_scale = None
        _thresh_r = None
        
        # Mortality stats (computed before any structural changes)
        mortality_stats = self._compute_mortality_stats(epoch) if self.birth_epoch is not None else {}
        
        # ── Save optimizer state before any structural changes ──
        saved_opt_state = self._save_optimizer_state()
        self._init_idx_tracker()
        
        # ══════════════════════════════════════════════════════════════
        # STEP 1: PRUNE (before densification — no newborn massacre)
        # ══════════════════════════════════════════════════════════════
        prune_until = getattr(self.cfg, 'prune_until_epoch', 120)
        densify_interval = getattr(self.cfg, 'densification_epoch_interval', 10)
        grace_cycles = getattr(self.cfg, 'prune_grace_cycles', 1)
        grace_epochs = grace_cycles * densify_interval
        
        if epoch <= prune_until and self._xyz.shape[0] > self.cfg.min_gaussians:
            
            # ── Step 1a: Never-active cleanup ──
            never_active = (self.denom.squeeze() == 0)
            n_pruned_never_active = never_active.sum().item()
            if n_pruned_never_active > 0:
                n_after_never = self._xyz.shape[0] - n_pruned_never_active
                if n_after_never >= self.cfg.min_gaussians:
                    print(f"  EA-D | Pruning {n_pruned_never_active} never-active Gaussians")
                    self._prune_points(never_active)
                else:
                    n_pruned_never_active = 0
            
            # ── Step 1b: Age-gated |r| floor pruning ──
            if self._xyz.shape[0] > self.cfg.min_gaussians:
                r_abs_floor = getattr(self.cfg, 'prune_reflectivity_abs_floor', 0.01)
                _thresh_r = r_abs_floor
                reflectivity_mag = torch.abs(self._reflectivity).squeeze()
                low_r = (reflectivity_mag < r_abs_floor)
                
                # Age gate: only prune if old enough (birth_epoch == -1 are originals, always pruneable)
                if self.birth_epoch is not None and grace_epochs > 0:
                    is_original = (self.birth_epoch == -1)
                    is_old_enough = (epoch - self.birth_epoch >= grace_epochs) & (self.birth_epoch >= 0)
                    age_eligible = is_original | is_old_enough
                    prune_mask = low_r & age_eligible
                else:
                    prune_mask = low_r
                
                n_pruned_low_r = prune_mask.sum().item()
                n_pruned = n_pruned_low_r + n_pruned_never_active
                
                n_protected_young = (low_r & ~prune_mask).sum().item() if self.birth_epoch is not None else 0
                print(f"  EA-D | Prune: |r| < {r_abs_floor} → {n_pruned_low_r} pruned"
                      f" ({n_protected_young} young protected)"
                      f" (never-active already cleaned: {n_pruned_never_active})")
                
                if n_pruned > 0:
                    self._prune_points(prune_mask)
        
        # ══════════════════════════════════════════════════════════════
        # STEP 2: COMPUTE SELECTION SIGNALS (shared for clone & split)
        # ══════════════════════════════════════════════════════════════
        
        # Error attribution scores (the EA selection signal)
        error_scores = self.error_attribution_accum.squeeze() / (self.denom.squeeze() + 1e-7)
        error_scores[error_scores.isnan()] = 0.0
        observed_mask = (self.denom.squeeze() > 0)
        n_observed = observed_mask.sum().item()
        n_after_cleanup = self._xyz.shape[0]
        
        # xyz gradient magnitude (diagnostics only)
        grads = self.xyz_gradient_accum / (torch.sqrt(self.denom + 1) + 1e-7)
        grads[grads.isnan()] = 0.0
        
        # Compute offset directions from gradient direction accumulators
        avg_dir = self.xyz_gradient_dir_accum / (self.denom + 1e-8)  # [N, 3]
        dir_magnitude = torch.norm(avg_dir, dim=-1, keepdim=True)    # [N, 1]
        offset_directions = -F.normalize(avg_dir, dim=-1)            # toward loss reduction
        
        # Fallback for ambiguous direction (gradient cancellation)
        ambiguous = (dir_magnitude.squeeze() < 1e-6)
        if ambiguous.any():
            major_axis = self._get_major_axis(
                self._quaternion[ambiguous], self.get_scaling()[ambiguous]
            )
            offset_directions[ambiguous] = major_axis
        
        # ── Diagnostics ──
        if n_observed > 0:
            e_obs = error_scores[observed_mask]
            g_obs = grads[observed_mask].squeeze()
            d_obs = self.denom[observed_mask]
            cleanup_note = f"  [cleaned {n_pruned_never_active} never-active]" if n_pruned_never_active > 0 else ""
            print(f"  EA-D | Observed: {n_observed}/{n_after_cleanup} ({100*n_observed/n_after_cleanup:.1f}%){cleanup_note}")
            print(f"       | Avg obs/Gaussian: {d_obs.mean().item():.1f}")
            print(f"       | Error scores (observed): min={e_obs.min().item():.2e}, "
                  f"max={e_obs.max().item():.2e}, median={e_obs.median().item():.2e}")
            print(f"       | Grads (diagnostic): min={g_obs.min().item():.2e}, "
                  f"max={g_obs.max().item():.2e}, median={g_obs.median().item():.2e}")
            n_ambiguous = ambiguous.sum().item()
            if n_ambiguous > 0:
                print(f"       | Ambiguous gradient direction: {n_ambiguous} Gaussians (using major axis fallback)")
        else:
            print(f"  EA-D | No observed Gaussians — skipping densification")
            n_after = self._xyz.shape[0]
            if n_after != n_before:
                self.training_setup()
                self._restore_optimizer_state(saved_opt_state)
            else:
                self._idx_tracker = None  # Clean up tracker when no structural changes
            self.reset_densification_stats()
            return {'n_before': n_before, 'n_after': n_after,
                    'n_pruned': n_pruned, 'n_pruned_low_r': n_pruned_low_r,
                    'n_pruned_never_active': n_pruned_never_active,
                    'n_cloned': 0, 'n_split': 0, 'n_parents_removed': 0,
                    'n_children_added': 0, 'n_capped': 0, 'n_observed': 0,
                    'ea_threshold': None, 'scale_threshold': None, 'r_threshold': _thresh_r,
                    'in_clone_split_window': False, 'in_prune_window': (epoch <= prune_until),
                    'epoch': epoch, 'mortality': mortality_stats}
        
        # ══════════════════════════════════════════════════════════════
        # STEP 3: CLONE + SPLIT (only during productive phase)
        # ══════════════════════════════════════════════════════════════
        densify_until = getattr(self.cfg, 'densify_until_epoch', 80)
        if epoch <= densify_until and self._xyz.shape[0] < max_gaussians:
            
            # ERROR-ATTRIBUTION candidate selection
            ea_percentile = getattr(self.cfg, 'densify_ea_percentile', 90) / 100.0
            ea_threshold = torch.quantile(error_scores[observed_mask], ea_percentile)
            _thresh_error = ea_threshold.item()
            
            scales = self.get_scaling()               # [N, 3]
            max_scales = scales.max(dim=1).values      # [N]
            scale_pct = getattr(self.cfg, 'split_scale_percentile', 75) / 100.0
            scale_threshold = torch.quantile(max_scales[observed_mask], scale_pct)
            _thresh_scale = scale_threshold.item()
            
            # Select by error attribution score
            candidates = (error_scores >= ea_threshold) & observed_mask
            
            # Discriminate split vs clone by scale
            clone_mask = candidates & (max_scales <= scale_threshold)
            split_mask = candidates & (max_scales > scale_threshold)
            
            print(f"       | EA threshold (P{int(ea_percentile*100)}): {ea_threshold.item():.2e}")
            print(f"       | Scale threshold (P{int(scale_pct*100)}): {scale_threshold.item():.2f}")
            print(f"       | Candidates: {candidates.sum().item()} "
                  f"(clone={clone_mask.sum().item()}, split={split_mask.sum().item()})")
            
            # Budget management:
            # Clone: +1 per parent (keep parent + add 1 companion)
            # Split: +1 per parent (remove parent + add 2 children = net +1)
            n_clone_candidates = clone_mask.sum().item()
            n_split_candidates = split_mask.sum().item()
            total_net_growth = n_clone_candidates + n_split_candidates  # each adds net +1
            headroom = max_gaussians - self._xyz.shape[0]
            
            if total_net_growth > headroom and headroom > 0:
                # Trim by error-attribution priority: keep highest-EA candidates
                all_candidate_indices = torch.where(candidates)[0]
                all_candidate_ea = error_scores[all_candidate_indices]
                _, sorted_idx = all_candidate_ea.sort(descending=True)
                keep_indices = set(all_candidate_indices[sorted_idx[:headroom]].tolist())
                
                clone_mask = clone_mask.clone()
                split_mask = split_mask.clone()
                for idx in torch.where(candidates)[0].tolist():
                    if idx not in keep_indices:
                        clone_mask[idx] = False
                        split_mask[idx] = False
                
                print(f"       | Budget limited: {total_net_growth} → {headroom}")
            
            # Execute Clone FIRST (doesn't change indices of split candidates)
            n_cloned = self.densify_and_clone(
                clone_mask, offset_directions, birth_epoch=epoch
            )
            
            # Pad masks for newly appended clone companions
            if n_cloned > 0:
                pad = torch.zeros(n_cloned, dtype=torch.bool, device="cuda")
                split_mask = torch.cat([split_mask, pad])
                offset_directions = torch.cat([
                    offset_directions,
                    torch.zeros(n_cloned, 3, device="cuda")
                ])
            
            # Execute Split (removes parents + adds 2× children)
            if self._xyz.shape[0] < max_gaussians:
                n_split_candidates_final = split_mask.sum().item()
                n_split = self.densify_and_split(
                    split_mask, offset_directions, birth_epoch=epoch
                )
                n_parents_removed = n_split
                n_children_added = 2 * n_split
            
            # Cap total count if still over budget
            if self._xyz.shape[0] > max_gaussians:
                excess = self._xyz.shape[0] - max_gaussians
                n_capped = excess
                current_ea = self.error_attribution_accum.squeeze()
                _, weakest_idx = current_ea.sort()
                prune_cap = torch.zeros(self._xyz.shape[0], dtype=torch.bool, device="cuda")
                prune_cap[weakest_idx[:excess]] = True
                self._prune_points(prune_cap)
                print(f"       | Capped: removed {excess} lowest-EA Gaussians")
            
            clone_r_fraction = getattr(self.cfg, 'clone_r_fraction', 0.1)
            print(f"       | Clone r_fraction: {clone_r_fraction:.2f}")
        
        n_after = self._xyz.shape[0]
        
        # ── Rebuild optimizer with state preservation ──
        self.training_setup()
        self._restore_optimizer_state(saved_opt_state)
        
        # Reset accumulators for next accumulation period
        self.reset_densification_stats()
        
        stats = {
            'epoch': epoch,
            'n_before': n_before,
            'n_after': n_after,
            'n_cloned': n_cloned,
            'n_split': n_split,
            'n_parents_removed': n_parents_removed,
            'n_children_added': n_children_added,
            'n_pruned': n_pruned,
            'n_pruned_low_r': n_pruned_low_r,
            'n_pruned_never_active': n_pruned_never_active,
            'n_capped': n_capped,
            'n_observed': n_observed,
            'ea_threshold': _thresh_error,
            'scale_threshold': _thresh_scale,
            'r_threshold': _thresh_r,
            'in_clone_split_window': (epoch <= getattr(self.cfg, 'densify_until_epoch', 80)),
            'in_prune_window': (epoch <= prune_until),
            'mortality': mortality_stats,
        }
        
        print(f"  EA-D | Result: {n_before} → {n_after} "
              f"(+{n_cloned} clone, +{n_children_added} children/-{n_parents_removed} parents split, "
              f"-{n_pruned} prune, -{n_pruned_never_active} never-active)")
        if mortality_stats:
            print(f"       | Mortality: {mortality_stats.get('n_companions', 0)} companions alive, "
                  f"{mortality_stats.get('survival_rate', 0)*100:.0f}% survival rate")
        
        return stats
    
    def reset_opacity(self):
        """No-op for the signed-r model.

        Kept for API compatibility with prior 3DGS code paths. Resetting
        reflectivity here would destroy learned tissue scattering, since
        ``r`` is physics-meaningful (signed) rather than an opacity logit.
        """
        pass

    def render_scattering_field(self, W2P, img_W, img_H):
        """Render the signed scattering field ``S(p)`` via the BIG-R kernel.

        The Renderer composes this with the ReLU + Beer-Lambert saturation
        to obtain the final intensity. Returns the raw signed map.
        """
        return bigr_evaluate(
            means=self._xyz,
            quaternions=self._quaternion,
            scales=self._scale,
            reflectivities=self._reflectivity,
            W2P=W2P,
            sigma_E=self.cfg.elevation_sigma,
            img_W=img_W, img_H=img_H,
            kappa_min=self.cfg.kappa_min,
            min_contribution=self.cfg.min_contribution,
            chi2_2d_thresh=self.cfg.chi2_2d_thresh,
        )
