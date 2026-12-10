/*
 * CUDA Kernel for BIGUS — Beam-Integrated Gaussian Splatting for Ultrasound
 * Signed BIG-R: Beam-Integrated Gaussian Rendering with Signed Accumulation
 *
 * Each Gaussian carries a signed reflectivity r_i (no positivity activation).
 * The signed scattering field accumulated per pixel is
 *
 *     S(p) = Σ_i r_i · κ₀_i · Φ_2D(p, i)
 *
 * where κ₀_i is the analytic elevation-beam integral of the 3D Gaussian
 * (closed form via Schur-complement marginalization over z), Φ_2D is the
 * resulting 2D in-plane Gaussian, and a linear parallax-correction term
 * ℓ_i shifts that Gaussian by Ã⁻¹ℓ. Python then applies a ReLU gate and
 * Beer-Lambert saturation:  ĉ(p) = 1 − exp(−γ · ReLU(S(p))).
 *
 * Pipeline (Tesla V100 / sm_70, Volta):
 *   Phase 1  — one thread per Gaussian
 *     · Normalize quaternion; build world inverse-covariance Λ = R S⁻² Rᵀ.
 *     · Transform mean and Λ to probe space (congruence).
 *     · Schur complement:  c̃ = c + λ_E ;  Ã = A − bbᵀ/c̃ ;  κ₀ via marginal.
 *     · Linear (parallax) term:  ℓ = (λ_E μ_z / c̃) · b.
 *     · 2D bounding box + per-Gaussian culling (reflectivity / κ₀ / empty bbox).
 *   Phase 2  — one block per active Gaussian
 *     · Per pixel:  exp(−½ vᵀÃv + ℓᵀv) · κ₀ · r → atomicAdd into S.
 *   Backward
 *     · 10 per-thread reduction accumulators, warp + block reduction;
 *       full Schur backward chain; congruence back to the world frame;
 *       unit-quaternion projection. Emits a side-channel error
 *       attribution Σ|∂L/∂S| · Φ for EA-D primitive selection.
 *
 * This is the gradcheck-verified numerical core of the paper. Touch only
 * comments and named constants below.
 */

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda.h>

// ===================================================================
// Named numerical-safety constants (no behaviour change vs prior magic
// literals; named here for self-documentation).
// ===================================================================
constexpr float REFLECTIVITY_FLOOR = 1e-7f;   // Phase 1 early-exit cull on |r|
constexpr float DET_FLOOR          = 1e-10f;  // 2D bbox determinant floor
constexpr float GRAD_S_FLOOR       = 1e-15f;  // backward |grad_S| skip threshold

// ===================================================================
// Device Helper Functions
// ===================================================================

__device__ __forceinline__ float fast_exp(float x) {
    return __expf(x);
}

__device__ __forceinline__ float fast_div(float a, float b) {
    return __fdividef(a, b);
}

__device__ __forceinline__ float fast_rsqrt(float x) {
    return rsqrtf(x);
}

__device__ __forceinline__ void normalize_quaternion(const float4& q, float4& q_norm) {
    float sq_sum = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
    float inv_norm = fast_rsqrt(sq_sum + 1e-7f);
    q_norm.x = q.x * inv_norm;
    q_norm.y = q.y * inv_norm;
    q_norm.z = q.z * inv_norm;
    q_norm.w = q.w * inv_norm;
}

__device__ __forceinline__ void quaternion_to_rotation_matrix(const float4& q, float* R) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    R[0] = 1.0f - 2.0f * (y*y + z*z);
    R[1] = 2.0f * (x*y - w*z);
    R[2] = 2.0f * (x*z + w*y);
    R[3] = 2.0f * (x*y + w*z);
    R[4] = 1.0f - 2.0f * (x*x + z*z);
    R[5] = 2.0f * (y*z - w*x);
    R[6] = 2.0f * (x*z - w*y);
    R[7] = 2.0f * (y*z + w*x);
    R[8] = 1.0f - 2.0f * (x*x + y*y);
}

__device__ __forceinline__ void build_inverse_covariance(
    const float* R,
    const float3& scale,
    float* inv_cov,
    float beta = 1e-6f
) {
    float sx = fast_exp(scale.x) + beta;
    float sy = fast_exp(scale.y) + beta;
    float sz = fast_exp(scale.z) + beta;
    float inv_sx = fast_div(1.0f, sx);
    float inv_sy = fast_div(1.0f, sy);
    float inv_sz = fast_div(1.0f, sz);

    float RSinv[9];
    RSinv[0] = R[0] * inv_sx; RSinv[1] = R[1] * inv_sy; RSinv[2] = R[2] * inv_sz;
    RSinv[3] = R[3] * inv_sx; RSinv[4] = R[4] * inv_sy; RSinv[5] = R[5] * inv_sz;
    RSinv[6] = R[6] * inv_sx; RSinv[7] = R[7] * inv_sy; RSinv[8] = R[8] * inv_sz;

    inv_cov[0] = RSinv[0]*RSinv[0] + RSinv[1]*RSinv[1] + RSinv[2]*RSinv[2];
    inv_cov[1] = RSinv[0]*RSinv[3] + RSinv[1]*RSinv[4] + RSinv[2]*RSinv[5];
    inv_cov[2] = RSinv[0]*RSinv[6] + RSinv[1]*RSinv[7] + RSinv[2]*RSinv[8];
    inv_cov[3] = inv_cov[1];
    inv_cov[4] = RSinv[3]*RSinv[3] + RSinv[4]*RSinv[4] + RSinv[5]*RSinv[5];
    inv_cov[5] = RSinv[3]*RSinv[6] + RSinv[4]*RSinv[7] + RSinv[5]*RSinv[8];
    inv_cov[6] = inv_cov[2];
    inv_cov[7] = inv_cov[5];
    inv_cov[8] = RSinv[6]*RSinv[6] + RSinv[7]*RSinv[7] + RSinv[8]*RSinv[8];
}

__device__ __forceinline__ float3 transform_point(const float3& p, const float* W2P) {
    float3 result;
    result.x = W2P[0]*p.x + W2P[1]*p.y + W2P[2]*p.z + W2P[3];
    result.y = W2P[4]*p.x + W2P[5]*p.y + W2P[6]*p.z + W2P[7];
    result.z = W2P[8]*p.x + W2P[9]*p.y + W2P[10]*p.z + W2P[11];
    return result;
}

__device__ __forceinline__ void transform_covariance(
    const float* inv_cov,
    const float* W2P,
    float* inv_cov_probe
) {
    float R[9];
    R[0] = W2P[0]; R[1] = W2P[1]; R[2] = W2P[2];
    R[3] = W2P[4]; R[4] = W2P[5]; R[5] = W2P[6];
    R[6] = W2P[8]; R[7] = W2P[9]; R[8] = W2P[10];

    float temp[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            temp[i*3 + j] = 0.0f;
            for (int k = 0; k < 3; k++) {
                temp[i*3 + j] += inv_cov[i*3 + k] * R[j*3 + k];
            }
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            inv_cov_probe[i*3 + j] = 0.0f;
            for (int k = 0; k < 3; k++) {
                inv_cov_probe[i*3 + j] += R[i*3 + k] * temp[k*3 + j];
            }
        }
    }
}

__device__ __forceinline__ float compute_mahalanobis(const float3& diff, const float* inv_cov) {
    float tmp0 = fmaf(inv_cov[0], diff.x, fmaf(inv_cov[1], diff.y, inv_cov[2] * diff.z));
    float tmp1 = fmaf(inv_cov[1], diff.x, fmaf(inv_cov[4], diff.y, inv_cov[5] * diff.z));
    float tmp2 = fmaf(inv_cov[2], diff.x, fmaf(inv_cov[5], diff.y, inv_cov[8] * diff.z));
    return fmaf(diff.x, tmp0, fmaf(diff.y, tmp1, diff.z * tmp2));
}

// ===================================================================
// Signed BIG-R: Precomputed Data
// Phase 1 computes these once per Gaussian; Phase 2 reads them per pixel.
// ===================================================================
struct GaussianPrecomp {
    // Forward quantities (used by Phase 2 splatting)
    float a_tilde[3];      // Schur complement: [a00, a01, a11] (symmetric 2x2)
    float kappa0;           // Elevation decay scalar
    float reflectivity;     // Signed reflectivity r_i (unconstrained)
    float mu_xy[2];         // Projected center in probe space (x, y)
    float mu_z;             // Probe-space z (for backward chain)
    float ell[2];           // Linear term coefficients [ell_0, ell_1] from beam integration
    int   bbox[4];          // Pixel bounds: [x_min, x_max, y_min, y_max]
    // Backward-pass intermediates
    float inv_c_tilde;      // 1/(c + lambda_E)
    float b[2];             // Coupling vector b0, b1 from Lambda_p
    float c;                // Lambda_p[2,2] (z-precision in probe space)
    float R_w2p[9];         // Probe rotation (3x3 block of W2P)
    float inv_cov[9];       // World-space precision
    float R[9];             // World-space rotation matrix from quaternion
    float scale[3];         // Original log-scale params
    float q_norm[4];        // Normalized quaternion [w,x,y,z]
    float q_raw[4];         // Raw quaternion (for normalization Jacobian)
};


// ===================================================================
// Signed BIG-R Phase 1: Per-Gaussian Setup Kernel (Forward)
// One thread per Gaussian.
// ===================================================================
__global__ void bigr_phase1_forward_kernel(
    const float* __restrict__ means,              // [M, 3]
    const float* __restrict__ quaternions,         // [M, 4]
    const float* __restrict__ scales,              // [M, 3]
    const float* __restrict__ reflectivities,      // [M] signed reflectivity
    const float* __restrict__ W2P,                 // [4, 4] row-major
    GaussianPrecomp* __restrict__ precomp,         // [M]
    int* __restrict__ active_flags,                // [M]
    const int M,
    const float lambda_E,
    const float kappa_min,
    const float min_contribution,
    const float chi2_2d_thresh,
    const int img_W, const int img_H
) {
    __shared__ float W2P_shared[16];
    if (threadIdx.x < 16) {
        W2P_shared[threadIdx.x] = W2P[threadIdx.x];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    // --- Load parameters ---
    float3 mean;
    mean.x = means[idx * 3 + 0];
    mean.y = means[idx * 3 + 1];
    mean.z = means[idx * 3 + 2];

    float4 quat;
    quat.x = quaternions[idx * 4 + 0];
    quat.y = quaternions[idx * 4 + 1];
    quat.z = quaternions[idx * 4 + 2];
    quat.w = quaternions[idx * 4 + 3];

    float3 scale;
    scale.x = scales[idx * 3 + 0];
    scale.y = scales[idx * 3 + 1];
    scale.z = scales[idx * 3 + 2];

    // --- Load signed reflectivity (no activation) ---
    const float reflectivity = reflectivities[idx];

    // Early exit for near-zero reflectivity
    if (fabsf(reflectivity) < REFLECTIVITY_FLOOR) {
        active_flags[idx] = 0;
        return;
    }

    // --- Normalize quaternion ---
    float4 q_norm;
    normalize_quaternion(quat, q_norm);

    // --- Build rotation matrix ---
    float R_mat[9];
    quaternion_to_rotation_matrix(q_norm, R_mat);

    // --- Build world-space inverse covariance ---
    float inv_cov[9];
    build_inverse_covariance(R_mat, scale, inv_cov);

    // --- Transform mean to probe space ---
    float3 mean_probe = transform_point(mean, W2P_shared);

    // --- Transform precision to probe space ---
    float inv_cov_probe[9];
    transform_covariance(inv_cov, W2P_shared, inv_cov_probe);

    // --- Extract precision block partition ---
    const float A00 = inv_cov_probe[0], A01 = inv_cov_probe[1];
    const float A11 = inv_cov_probe[4];
    const float b0 = inv_cov_probe[2], b1 = inv_cov_probe[5];
    const float c = inv_cov_probe[8];

    // --- BIG-R Schur complement ---
    const float c_tilde = c + lambda_E;
    const float inv_c_tilde = fast_div(1.0f, c_tilde);

    const float a00 = A00 - b0 * b0 * inv_c_tilde;
    const float a01 = A01 - b0 * b1 * inv_c_tilde;
    const float a11 = A11 - b1 * b1 * inv_c_tilde;

    // --- Elevation decay kappa0 ---
    const float mu_z = mean_probe.z;
    const float kappa0 = sqrtf(2.0f * M_PI * inv_c_tilde)
                       * fast_exp(-0.5f * c * lambda_E * inv_c_tilde * mu_z * mu_z);

    if (kappa0 < kappa_min) {
        active_flags[idx] = 0;
        return;
    }

    // --- Beam-integration linear term (elevation parallax correction) ---
    // From the exact elevation integral: ell = (lambda_E * mu_z / c_tilde) * b.
    // Captures the in-plane peak shift induced by beam weighting an off-plane
    // tilted Gaussian (paper §2.2, Eq. 11).
    const float ell_0 = lambda_E * mu_z * inv_c_tilde * b0;
    const float ell_1 = lambda_E * mu_z * inv_c_tilde * b1;

    // --- 2D bounding box (centered on shifted peak) ---
    const float det_a = a00 * a11 - a01 * a01;
    const float inv_det = fast_div(1.0f, fmaxf(det_a, DET_FLOOR));
    const float var_x = a11 * inv_det;
    const float var_y = a00 * inv_det;

    // Compute center shift delta = A_tilde^{-1} * ell for bounding box
    const float delta_x = ( a11 * ell_0 - a01 * ell_1) * inv_det;
    const float delta_y = (-a01 * ell_0 + a00 * ell_1) * inv_det;
    const float shifted_cx = mean_probe.x + delta_x;
    const float shifted_cy = mean_probe.y + delta_y;

    const float k_chi2 = sqrtf(chi2_2d_thresh);
    const float half_w = k_chi2 * sqrtf(fmaxf(var_x, 1e-6f));
    const float half_h = k_chi2 * sqrtf(fmaxf(var_y, 1e-6f));

    const int x_min = max(0, (int)floorf(shifted_cx - half_w));
    const int x_max = min(img_W - 1, (int)ceilf(shifted_cx + half_w));
    const int y_min = max(0, (int)floorf(shifted_cy - half_h));
    const int y_max = min(img_H - 1, (int)ceilf(shifted_cy + half_h));

    if (x_min > x_max || y_min > y_max) {
        active_flags[idx] = 0;
        return;
    }

    active_flags[idx] = 1;

    // --- Store precomputed data ---
    GaussianPrecomp& pc = precomp[idx];
    pc.a_tilde[0] = a00; pc.a_tilde[1] = a01; pc.a_tilde[2] = a11;
    pc.kappa0 = kappa0;
    pc.reflectivity = reflectivity;
    pc.mu_xy[0] = mean_probe.x; pc.mu_xy[1] = mean_probe.y;
    pc.mu_z = mu_z;
    pc.ell[0] = ell_0; pc.ell[1] = ell_1;
    pc.bbox[0] = x_min; pc.bbox[1] = x_max; pc.bbox[2] = y_min; pc.bbox[3] = y_max;
    pc.inv_c_tilde = inv_c_tilde;
    pc.b[0] = b0; pc.b[1] = b1;
    pc.c = c;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            pc.R_w2p[i * 3 + j] = W2P_shared[i * 4 + j];
    for (int i = 0; i < 9; i++) pc.inv_cov[i] = inv_cov[i];
    for (int i = 0; i < 9; i++) pc.R[i] = R_mat[i];
    pc.scale[0] = scale.x; pc.scale[1] = scale.y; pc.scale[2] = scale.z;
    pc.q_norm[0] = q_norm.x; pc.q_norm[1] = q_norm.y;
    pc.q_norm[2] = q_norm.z; pc.q_norm[3] = q_norm.w;
    pc.q_raw[0] = quat.x; pc.q_raw[1] = quat.y;
    pc.q_raw[2] = quat.z; pc.q_raw[3] = quat.w;
}


// ===================================================================
// Signed BIG-R Phase 2: Gaussian-Centric Splatting (Forward)
// One block per active Gaussian. Accumulates signed scattering field
// S(p) via atomicAdd into a single buffer.
// ===================================================================
__global__ void bigr_phase2_forward_kernel(
    const GaussianPrecomp* __restrict__ precomp,
    const int* __restrict__ active_indices,
    float* __restrict__ S,
    const int M_active,
    const int img_W,
    const float min_contribution
) {
    const int active_idx = blockIdx.x;
    if (active_idx >= M_active) return;

    const int gauss_idx = active_indices[active_idx];

    __shared__ float s_a[3], s_mu[2], s_ell[2];
    __shared__ float s_kappa0, s_reflectivity;
    __shared__ int s_bbox[4];

    if (threadIdx.x == 0) {
        const GaussianPrecomp& pc = precomp[gauss_idx];
        s_a[0] = pc.a_tilde[0]; s_a[1] = pc.a_tilde[1]; s_a[2] = pc.a_tilde[2];
        s_kappa0 = pc.kappa0;
        s_reflectivity = pc.reflectivity;
        s_mu[0] = pc.mu_xy[0]; s_mu[1] = pc.mu_xy[1];
        s_ell[0] = pc.ell[0]; s_ell[1] = pc.ell[1];
        s_bbox[0] = pc.bbox[0]; s_bbox[1] = pc.bbox[1];
        s_bbox[2] = pc.bbox[2]; s_bbox[3] = pc.bbox[3];
    }
    __syncthreads();

    const int bbox_w = s_bbox[1] - s_bbox[0] + 1;
    const int bbox_h = s_bbox[3] - s_bbox[2] + 1;
    const int n_pixels = bbox_w * bbox_h;

    const float base = s_reflectivity * s_kappa0;

    for (int p = threadIdx.x; p < n_pixels; p += blockDim.x) {
        const int local_x = p % bbox_w;
        const int local_y = p / bbox_w;
        const int px = s_bbox[0] + local_x;
        const int py = s_bbox[2] + local_y;
        const int pixel_idx = py * img_W + px;

        const float vx = (float)px - s_mu[0];
        const float vy = (float)py - s_mu[1];
        const float mahal_2d = vx * vx * s_a[0] + 2.0f * vx * vy * s_a[1] + vy * vy * s_a[2];
        const float linear = s_ell[0] * vx + s_ell[1] * vy;
        const float exp_val = fast_exp(-0.5f * mahal_2d + linear);

        if (fabsf(base) * exp_val < min_contribution) continue;

        atomicAdd(&S[pixel_idx], base * exp_val);
    }
}


// ===================================================================
// Signed BIG-R Host Launch: Two-Phase Forward Pass
// Returns (S, precomp_buffer, active_indices)
// ===================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
bigr_forward_cuda(
    torch::Tensor means,
    torch::Tensor quaternions,
    torch::Tensor scales,
    torch::Tensor reflectivities,
    torch::Tensor W2P,
    float lambda_E,
    int img_W, int img_H,
    float kappa_min,
    float min_contribution,
    float chi2_2d_thresh
) {
    TORCH_CHECK(means.is_cuda(), "means must be on CUDA");
    TORCH_CHECK(means.dim() == 2 && means.size(1) == 3, "means must be [M, 3]");
    TORCH_CHECK(quaternions.dim() == 2 && quaternions.size(1) == 4, "quaternions must be [M, 4]");
    TORCH_CHECK(scales.dim() == 2 && scales.size(1) == 3, "scales must be [M, 3]");
    TORCH_CHECK(reflectivities.dim() == 1, "reflectivities must be [M]");
    TORCH_CHECK(W2P.dim() == 2 && W2P.size(0) == 4 && W2P.size(1) == 4, "W2P must be [4, 4]");

    const int M = means.size(0);
    auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(means.device());
    auto int_opts = torch::TensorOptions().dtype(torch::kInt32).device(means.device());

    if (M == 0) {
        auto S = torch::zeros({img_H * img_W}, float_opts);
        auto precomp_buf = torch::empty({0}, torch::TensorOptions().dtype(torch::kByte).device(means.device()));
        auto active_indices = torch::empty({0}, int_opts);
        return std::make_tuple(S, precomp_buf, active_indices);
    }

    const int64_t precomp_bytes = (int64_t)M * (int64_t)sizeof(GaussianPrecomp);
    auto precomp_buf = torch::empty({precomp_bytes},
                                     torch::TensorOptions().dtype(torch::kByte).device(means.device()));
    GaussianPrecomp* precomp = reinterpret_cast<GaussianPrecomp*>(precomp_buf.data_ptr());

    auto active_flags = torch::zeros({M}, int_opts);

    // ---- Phase 1 ----
    const int BLOCK_P1 = 256;
    dim3 block1(BLOCK_P1);
    dim3 grid1((M + BLOCK_P1 - 1) / BLOCK_P1);

    bigr_phase1_forward_kernel<<<grid1, block1>>>(
        means.data_ptr<float>(),
        quaternions.data_ptr<float>(),
        scales.data_ptr<float>(),
        reflectivities.data_ptr<float>(),
        W2P.data_ptr<float>(),
        precomp,
        active_flags.data_ptr<int>(),
        M, lambda_E, kappa_min, min_contribution, chi2_2d_thresh, img_W, img_H
    );

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "BIG-R Phase 1 failed: ", cudaGetErrorString(err));

    // ---- Stream compaction ----
    auto active_indices = active_flags.nonzero().squeeze(-1).to(torch::kInt32).contiguous();
    const int M_active = active_indices.size(0);

    auto S = torch::zeros({img_H * img_W}, float_opts);

    if (M_active > 0) {
        // ---- Phase 2 ----
        const int BLOCK_P2 = 256;
        dim3 block2(BLOCK_P2);
        dim3 grid2(M_active);

        bigr_phase2_forward_kernel<<<grid2, block2>>>(
            precomp,
            active_indices.data_ptr<int>(),
            S.data_ptr<float>(),
            M_active, img_W, min_contribution
        );

        err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "BIG-R Phase 2 forward failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(S, precomp_buf, active_indices);
}


// ===================================================================
// Signed BIG-R Phase 2: Backward Kernel
// 10 per-thread accumulators:
//   da00, da01, da11      — Schur-complement Ã elements
//   dkappa0               — elevation marginal scalar
//   dreflectivity         — signed reflectivity r
//   dmu_x, dmu_y          — projected-mean position
//   dell0, dell1          — linear parallax-correction term ℓ
//   error_attrib          — per-Gaussian error attribution for EA-D
// ===================================================================

#define BIGR_BLOCK_SIZE 256
#define BIGR_NUM_WARPS (BIGR_BLOCK_SIZE / 32)

__global__ void bigr_phase2_backward_kernel(
    const GaussianPrecomp* __restrict__ precomp,
    const int* __restrict__ active_indices,
    const float* __restrict__ dL_dS,
    float* __restrict__ dL_dmeans,
    float* __restrict__ dL_dquaternions,
    float* __restrict__ dL_dscales,
    float* __restrict__ dL_dreflectivities,
    float* __restrict__ dL_derror_attrib,
    const int M_active,
    const int img_W,
    const float lambda_E,
    const float min_contribution
) {
    const int active_idx = blockIdx.x;
    if (active_idx >= M_active) return;

    const int orig_idx = active_indices[active_idx];

    __shared__ float s_a[3], s_mu[2], s_ell[2];
    __shared__ float s_kappa0, s_reflectivity;
    __shared__ int s_bbox[4];

    if (threadIdx.x == 0) {
        const GaussianPrecomp& pc = precomp[orig_idx];
        s_a[0] = pc.a_tilde[0]; s_a[1] = pc.a_tilde[1]; s_a[2] = pc.a_tilde[2];
        s_kappa0 = pc.kappa0;
        s_reflectivity = pc.reflectivity;
        s_mu[0] = pc.mu_xy[0]; s_mu[1] = pc.mu_xy[1];
        s_ell[0] = pc.ell[0]; s_ell[1] = pc.ell[1];
        s_bbox[0] = pc.bbox[0]; s_bbox[1] = pc.bbox[1];
        s_bbox[2] = pc.bbox[2]; s_bbox[3] = pc.bbox[3];
    }
    __syncthreads();

    const int bbox_w = s_bbox[1] - s_bbox[0] + 1;
    const int bbox_h = s_bbox[3] - s_bbox[2] + 1;
    const int n_pixels = bbox_w * bbox_h;


    const float a00 = s_a[0], a01 = s_a[1], a11 = s_a[2];
    const float kappa0 = s_kappa0;
    const float reflectivity = s_reflectivity;
    const float mu_x = s_mu[0], mu_y = s_mu[1];
    const float ell_0 = s_ell[0], ell_1 = s_ell[1];
    const float base_mag = fabsf(reflectivity) * kappa0;

    // 10 per-thread accumulators (9 gradient + 1 error attribution)
    float loc_da00 = 0.0f, loc_da01 = 0.0f, loc_da11 = 0.0f;
    float loc_dkappa0 = 0.0f;
    float loc_dreflectivity = 0.0f;
    float loc_dmu_x = 0.0f, loc_dmu_y = 0.0f;
    float loc_dell0 = 0.0f, loc_dell1 = 0.0f;
    float loc_error_attrib = 0.0f;

    for (int p = threadIdx.x; p < n_pixels; p += blockDim.x) {
        const int local_x = p % bbox_w;
        const int local_y = p / bbox_w;
        const int px = s_bbox[0] + local_x;
        const int py = s_bbox[2] + local_y;
        const int pixel_idx = py * img_W + px;

        const float vx = (float)px - mu_x;
        const float vy = (float)py - mu_y;
        const float mahal_2d = vx * vx * a00 + 2.0f * vx * vy * a01 + vy * vy * a11;
        const float linear = ell_0 * vx + ell_1 * vy;
        const float exp_val = fast_exp(-0.5f * mahal_2d + linear);

        if (base_mag * exp_val < min_contribution) continue;

        const float grad_S = dL_dS[pixel_idx];
        if (fabsf(grad_S) < GRAD_S_FLOOR) continue;

        const float Phi = kappa0 * exp_val;

        // eff_grad chains reflectivity into geometric backward:
        //   dL/d(geometric) = dL/dS * r * d(kappa0 * Phi_2D)/d(geometric)
        const float eff_grad = reflectivity * grad_S;

        const float dL_dmahal = -0.5f * Phi * eff_grad;

        loc_da00 += vx * vx * dL_dmahal;
        loc_da01 += 2.0f * vx * vy * dL_dmahal;
        loc_da11 += vy * vy * dL_dmahal;

        // dmu from quadratic (Mahalanobis) part
        loc_dmu_x -= 2.0f * (a00 * vx + a01 * vy) * dL_dmahal;
        loc_dmu_y -= 2.0f * (a01 * vx + a11 * vy) * dL_dmahal;
        // dmu from linear term: d(linear)/d(mu_x) = -ell_0, d(linear)/d(mu_y) = -ell_1
        const float Phi_eff = Phi * eff_grad;
        loc_dmu_x -= ell_0 * Phi_eff;
        loc_dmu_y -= ell_1 * Phi_eff;

        loc_dkappa0 += eff_grad * exp_val;

        // Linear term gradients: dL/d(ell_0) += vx * Phi * eff_grad
        loc_dell0 += vx * Phi_eff;
        loc_dell1 += vy * Phi_eff;

        // Reflectivity gradient: dL/dr = dL/dS * kappa0 * Phi_2D = grad_S * Phi
        loc_dreflectivity += grad_S * Phi;

        // Error attribution: |grad_S| * Phi = how much loss at this pixel
        // is attributable to this Gaussian. Accumulated for EA-D selection.
        loc_error_attrib += fabsf(grad_S) * Phi;
    }

    // ================================================================
    // Warp-level reduction (10 accumulators)
    // ================================================================
    const unsigned int FULL_MASK = 0xFFFFFFFF;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        loc_da00           += __shfl_down_sync(FULL_MASK, loc_da00, offset);
        loc_da01           += __shfl_down_sync(FULL_MASK, loc_da01, offset);
        loc_da11           += __shfl_down_sync(FULL_MASK, loc_da11, offset);
        loc_dkappa0        += __shfl_down_sync(FULL_MASK, loc_dkappa0, offset);
        loc_dreflectivity  += __shfl_down_sync(FULL_MASK, loc_dreflectivity, offset);
        loc_dmu_x          += __shfl_down_sync(FULL_MASK, loc_dmu_x, offset);
        loc_dmu_y          += __shfl_down_sync(FULL_MASK, loc_dmu_y, offset);
        loc_dell0          += __shfl_down_sync(FULL_MASK, loc_dell0, offset);
        loc_dell1          += __shfl_down_sync(FULL_MASK, loc_dell1, offset);
        loc_error_attrib   += __shfl_down_sync(FULL_MASK, loc_error_attrib, offset);
    }

    // ================================================================
    // Block-level reduction (10 shared memory rows)
    // ================================================================
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    __shared__ float s_reduce[10][BIGR_NUM_WARPS];

    if (lane_id == 0) {
        s_reduce[0][warp_id] = loc_da00;
        s_reduce[1][warp_id] = loc_da01;
        s_reduce[2][warp_id] = loc_da11;
        s_reduce[3][warp_id] = loc_dkappa0;
        s_reduce[4][warp_id] = loc_dreflectivity;
        s_reduce[5][warp_id] = loc_dmu_x;
        s_reduce[6][warp_id] = loc_dmu_y;
        s_reduce[7][warp_id] = loc_dell0;
        s_reduce[8][warp_id] = loc_dell1;
        s_reduce[9][warp_id] = loc_error_attrib;
    }
    __syncthreads();

    // ================================================================
    // Thread 0: reduce across warps, then Phase 1 backprop chain
    // ================================================================
    if (threadIdx.x == 0) {
        float sum_da00 = 0.0f, sum_da01 = 0.0f, sum_da11 = 0.0f;
        float sum_dkappa0 = 0.0f, sum_dreflectivity = 0.0f;
        float sum_dmu_x = 0.0f, sum_dmu_y = 0.0f;
        float sum_dell0 = 0.0f, sum_dell1 = 0.0f;
        float sum_error_attrib = 0.0f;

        for (int w = 0; w < BIGR_NUM_WARPS; w++) {
            sum_da00           += s_reduce[0][w];
            sum_da01           += s_reduce[1][w];
            sum_da11           += s_reduce[2][w];
            sum_dkappa0        += s_reduce[3][w];
            sum_dreflectivity  += s_reduce[4][w];
            sum_dmu_x          += s_reduce[5][w];
            sum_dmu_y          += s_reduce[6][w];
            sum_dell0          += s_reduce[7][w];
            sum_dell1          += s_reduce[8][w];
            sum_error_attrib   += s_reduce[9][w];
        }

        // ============================================================
        // Phase 1 Backprop Chain (geometric part)
        // ============================================================
        const GaussianPrecomp& pc = precomp[orig_idx];
        const float inv_c_tilde = pc.inv_c_tilde;
        const float b0 = pc.b[0], b1 = pc.b[1];
        const float c_val = pc.c;
        const float mu_z = pc.mu_z;

        // dL/dkappa0 -> dL/dmu_z and dL/dc
        // From kappa0 chain:
        float dL_dmu_z = sum_dkappa0 * kappa0 * (-c_val * lambda_E * inv_c_tilde * mu_z);
        // From ell chain: ell = lambda_E * mu_z * inv_c_tilde * b
        //   d(ell_0)/d(mu_z) = lambda_E * inv_c_tilde * b0
        //   d(ell_1)/d(mu_z) = lambda_E * inv_c_tilde * b1
        dL_dmu_z += (sum_dell0 * b0 + sum_dell1 * b1) * lambda_E * inv_c_tilde;

        const float inv_ct_sq = inv_c_tilde * inv_c_tilde;
        const float dL_dc_from_kappa = sum_dkappa0 * kappa0 * (
            -0.5f * inv_c_tilde - 0.5f * lambda_E * lambda_E * mu_z * mu_z * inv_ct_sq
        );

        // dL/dA_tilde -> dL/d(A, b, c) via Schur complement
        const float dL_dA00 = sum_da00;
        const float dL_dA01 = sum_da01;
        const float dL_dA11 = sum_da11;

        // dL/db from Schur complement + linear term (ell) chain
        //   Schur: d(a_tilde)/d(b0) contributions
        //   Ell:   d(ell_0)/d(b0) = lambda_E * mu_z * inv_c_tilde
        const float ell_chain = lambda_E * mu_z * inv_c_tilde;
        const float dL_db0 = sum_da00 * (-2.0f * b0 * inv_c_tilde)
                           + sum_da01 * (-b1 * inv_c_tilde)
                           + sum_dell0 * ell_chain;
        const float dL_db1 = sum_da11 * (-2.0f * b1 * inv_c_tilde)
                           + sum_da01 * (-b0 * inv_c_tilde)
                           + sum_dell1 * ell_chain;

        const float dL_dc_from_schur = (sum_da00 * b0 * b0
                                      + sum_da01 * b0 * b1
                                      + sum_da11 * b1 * b1) * inv_ct_sq;

        // dL/dc from ell chain: d(ell)/d(c) = lambda_E * mu_z * b * (-inv_c_tilde^2)
        const float dL_dc_from_ell = -(sum_dell0 * b0 + sum_dell1 * b1)
                                    * lambda_E * mu_z * inv_ct_sq;

        const float dL_dc = dL_dc_from_kappa + dL_dc_from_schur + dL_dc_from_ell;

        // Reassemble dL/dLambda_p
        float dL_dLambda_p[9];
        dL_dLambda_p[0] = dL_dA00;
        dL_dLambda_p[1] = sum_da01 * 0.5f;
        dL_dLambda_p[2] = dL_db0 * 0.5f;
        dL_dLambda_p[3] = sum_da01 * 0.5f;
        dL_dLambda_p[4] = dL_dA11;
        dL_dLambda_p[5] = dL_db1 * 0.5f;
        dL_dLambda_p[6] = dL_db0 * 0.5f;
        dL_dLambda_p[7] = dL_db1 * 0.5f;
        dL_dLambda_p[8] = dL_dc;

        // dL/dLambda_p -> dL/dLambda via congruence
        float temp[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                temp[i * 3 + j] = 0.0f;
                for (int k = 0; k < 3; k++) {
                    temp[i * 3 + j] += pc.R_w2p[k * 3 + i] * dL_dLambda_p[k * 3 + j];
                }
            }
        }
        float dL_dinv_cov[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                dL_dinv_cov[i * 3 + j] = 0.0f;
                for (int k = 0; k < 3; k++) {
                    dL_dinv_cov[i * 3 + j] += temp[i * 3 + k] * pc.R_w2p[k * 3 + j];
                }
            }
        }

        // dL/dLambda -> dL/d(scale, quaternion)
        float temp2[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                temp2[i * 3 + j] = 0.0f;
                for (int k = 0; k < 3; k++) {
                    temp2[i * 3 + j] += pc.R[k * 3 + i] * dL_dinv_cov[k * 3 + j];
                }
            }
        }
        float dL_dLambda[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                dL_dLambda[i * 3 + j] = 0.0f;
                for (int k = 0; k < 3; k++) {
                    dL_dLambda[i * 3 + j] += temp2[i * 3 + k] * pc.R[k * 3 + j];
                }
            }
        }

        const float sx_arg = fmaxf(-2.0f * pc.scale[0], -80.0f);
        const float sy_arg = fmaxf(-2.0f * pc.scale[1], -80.0f);
        const float sz_arg = fmaxf(-2.0f * pc.scale[2], -80.0f);

        const float sx_inv_sq = fast_exp(sx_arg) + 1e-6f;
        const float sy_inv_sq = fast_exp(sy_arg) + 1e-6f;
        const float sz_inv_sq = fast_exp(sz_arg) + 1e-6f;

        atomicAdd(&dL_dscales[orig_idx * 3 + 0], -2.0f * sx_inv_sq * dL_dLambda[0]);
        atomicAdd(&dL_dscales[orig_idx * 3 + 1], -2.0f * sy_inv_sq * dL_dLambda[4]);
        atomicAdd(&dL_dscales[orig_idx * 3 + 2], -2.0f * sz_inv_sq * dL_dLambda[8]);

        float S_inv_sq[3] = {sx_inv_sq, sy_inv_sq, sz_inv_sq};
        float dL_dR[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                dL_dR[i * 3 + j] = 0.0f;
                for (int k = 0; k < 3; k++) {
                    dL_dR[i * 3 + j] += 2.0f * dL_dinv_cov[i * 3 + k] * pc.R[k * 3 + j] * S_inv_sq[j];
                }
            }
        }

        const float w = pc.q_norm[0], x = pc.q_norm[1];
        const float y = pc.q_norm[2], z = pc.q_norm[3];

        const float dL_dqn_w = 2.0f * z * (dL_dR[3] - dL_dR[1])
                              + 2.0f * y * (dL_dR[2] - dL_dR[6])
                              + 2.0f * x * (dL_dR[7] - dL_dR[5]);
        const float dL_dqn_x = 2.0f * y * (dL_dR[1] + dL_dR[3])
                              + 2.0f * z * (dL_dR[2] + dL_dR[6])
                              + 2.0f * w * (dL_dR[7] - dL_dR[5])
                              - 4.0f * x * (dL_dR[4] + dL_dR[8]);
        const float dL_dqn_y = 2.0f * x * (dL_dR[1] + dL_dR[3])
                              + 2.0f * w * (dL_dR[2] - dL_dR[6])
                              + 2.0f * z * (dL_dR[5] + dL_dR[7])
                              - 4.0f * y * (dL_dR[0] + dL_dR[8]);
        const float dL_dqn_z = 2.0f * w * (dL_dR[3] - dL_dR[1])
                              + 2.0f * x * (dL_dR[2] + dL_dR[6])
                              + 2.0f * y * (dL_dR[5] + dL_dR[7])
                              - 4.0f * z * (dL_dR[0] + dL_dR[4]);

        const float qr_w = pc.q_raw[0], qr_x = pc.q_raw[1];
        const float qr_y = pc.q_raw[2], qr_z = pc.q_raw[3];
        const float q_sq_sum = qr_w*qr_w + qr_x*qr_x + qr_y*qr_y + qr_z*qr_z;
        const float inv_qnorm = 1.0f / sqrtf(q_sq_sum + 1e-7f);

        const float dot_prod = w * dL_dqn_w + x * dL_dqn_x + y * dL_dqn_y + z * dL_dqn_z;

        atomicAdd(&dL_dquaternions[orig_idx * 4 + 0], (dL_dqn_w - w * dot_prod) * inv_qnorm);
        atomicAdd(&dL_dquaternions[orig_idx * 4 + 1], (dL_dqn_x - x * dot_prod) * inv_qnorm);
        atomicAdd(&dL_dquaternions[orig_idx * 4 + 2], (dL_dqn_y - y * dot_prod) * inv_qnorm);
        atomicAdd(&dL_dquaternions[orig_idx * 4 + 3], (dL_dqn_z - z * dot_prod) * inv_qnorm);

        // dL/dmu_probe -> dL/dmu_world
        const float dmp0 = sum_dmu_x, dmp1 = sum_dmu_y, dmp2 = dL_dmu_z;

        atomicAdd(&dL_dmeans[orig_idx * 3 + 0],
                  pc.R_w2p[0] * dmp0 + pc.R_w2p[3] * dmp1 + pc.R_w2p[6] * dmp2);
        atomicAdd(&dL_dmeans[orig_idx * 3 + 1],
                  pc.R_w2p[1] * dmp0 + pc.R_w2p[4] * dmp1 + pc.R_w2p[7] * dmp2);
        atomicAdd(&dL_dmeans[orig_idx * 3 + 2],
                  pc.R_w2p[2] * dmp0 + pc.R_w2p[5] * dmp1 + pc.R_w2p[8] * dmp2);

        // Reflectivity: direct gradient (no activation chain)
        atomicAdd(&dL_dreflectivities[orig_idx], sum_dreflectivity);

        // Error attribution: accumulated |grad_S| * Phi for EA-D
        atomicAdd(&dL_derror_attrib[orig_idx], sum_error_attrib);

    }  // end thread 0
}


// ===================================================================
// Signed BIG-R Host Launch: Backward Pass
// Returns gradients for (means, quaternions, scales, reflectivities)
// plus per-Gaussian error attribution for EA-D selection.
// ===================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bigr_backward_cuda(
    torch::Tensor precomp_buf,
    torch::Tensor active_indices,
    torch::Tensor dL_dS,
    int M_total,
    int img_W,
    float lambda_E,
    float min_contribution
) {
    TORCH_CHECK(precomp_buf.is_cuda(), "precomp_buf must be on CUDA");
    TORCH_CHECK(active_indices.is_cuda(), "active_indices must be on CUDA");
    TORCH_CHECK(dL_dS.is_cuda(), "dL_dS must be on CUDA");

    const int M_active = active_indices.size(0);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(precomp_buf.device());

    auto dL_dmeans           = torch::zeros({M_total, 3}, opts);
    auto dL_dquaternions     = torch::zeros({M_total, 4}, opts);
    auto dL_dscales          = torch::zeros({M_total, 3}, opts);
    auto dL_dreflectivities  = torch::zeros({M_total}, opts);
    auto dL_derror_attrib    = torch::zeros({M_total}, opts);

    if (M_active > 0) {
        const GaussianPrecomp* precomp = reinterpret_cast<const GaussianPrecomp*>(
            precomp_buf.data_ptr());

        dim3 block(BIGR_BLOCK_SIZE);
        dim3 grid(M_active);

        bigr_phase2_backward_kernel<<<grid, block>>>(
            precomp,
            active_indices.data_ptr<int>(),
            dL_dS.data_ptr<float>(),
            dL_dmeans.data_ptr<float>(),
            dL_dquaternions.data_ptr<float>(),
            dL_dscales.data_ptr<float>(),
            dL_dreflectivities.data_ptr<float>(),
            dL_derror_attrib.data_ptr<float>(),
            M_active, img_W, lambda_E, min_contribution
        );

        cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "BIG-R backward kernel failed: ", cudaGetErrorString(err));
    }

    return std::make_tuple(dL_dmeans, dL_dquaternions, dL_dscales,
                           dL_dreflectivities, dL_derror_attrib);
}


// ===================================================================
// Python Bindings
// ===================================================================
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bigr_forward_cuda", &bigr_forward_cuda,
          "Signed BIG-R: Two-phase forward pass (signed accumulation)");
    m.def("bigr_backward_cuda", &bigr_backward_cuda,
          "Signed BIG-R: Backward pass (10 accumulators + Phase 1 chain + error attribution)");
}
