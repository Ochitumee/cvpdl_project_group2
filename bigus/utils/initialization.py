"""Initial Gaussian point-cloud construction for BIGUS.

Harris-corner probabilistic sampling of slice images, transformation to
world space, and cross-slice deduplication — the slice-based initialization
described in the paper (Gaussian field construction).
"""

import numpy as np
import torch
from scipy.spatial import cKDTree
from skimage.feature import corner_harris


def create_init_pcd(slices, nFrames=128, nPoints=262144, fPoints=1500, mask=None,
                    random_seed=42, cross_slice_dedup=True, dedup_min_distance=2.0):
    """Build the initial point cloud from ultrasound slices.

    Frames are sampled evenly across the sequence; each contributes points
    drawn by Harris-corner probability and transformed to world space.
    Optional cross-slice deduplication removes inter-slice redundancy.

    Args:
        slices: list[Slice].
        nFrames: number of frames to sample from.
        nPoints: target total point count (downsampled to this if exceeded).
        fPoints: points sampled per frame.
        mask: optional bool mask restricting valid pixels.
        random_seed: base random seed.
        cross_slice_dedup: if True, drop inter-slice-redundant points.
        dedup_min_distance: min distance between points from different slices.

    Returns:
        (points, colors): float32 tensors of shape (N, 3).
    """
    np.random.seed(random_seed)
    assert len(slices) > 0, "No slices provided."

    nFrames = min(nFrames, len(slices))
    frame_indices = np.linspace(0, len(slices) - 1, nFrames).astype(int)

    all_points, all_intensities, all_slice_ids = [], [], []
    for idx in frame_indices:
        slices[idx].set_used_in_pcd(True)
        us_slice = slices[idx]

        points_3d, intensities = _sample_slice_points(
            us_slice.image.numpy(), fPoints=fPoints, mask=mask,
            random_seed=random_seed + idx)
        if len(points_3d) == 0:
            continue

        # Transform sampled (x, y, z) points to world coordinates.
        ones = np.ones((points_3d.shape[0], 1))
        homogeneous = np.hstack([points_3d, ones])
        P2W_np = (us_slice.P2W.numpy() if torch.is_tensor(us_slice.P2W)
                  else us_slice.P2W)
        world_points = (P2W_np @ homogeneous.T).T[:, :3]

        all_points.append(world_points)
        all_intensities.append(intensities)
        all_slice_ids.append(np.full(len(world_points), idx, dtype=np.int32))

    if len(all_points) == 0:
        return (torch.zeros((0, 3), dtype=torch.float32),
                torch.zeros((0, 3), dtype=torch.float32))

    combined_points = np.vstack(all_points)
    combined_intensities = np.concatenate(all_intensities)
    combined_slice_ids = np.concatenate(all_slice_ids)
    print(f"Initial point cloud has {len(combined_points)} points "
          f"from {nFrames} slices.")

    # Remove inter-slice redundancy while preserving intra-slice density.
    if cross_slice_dedup and len(combined_points) > 0:
        combined_points, combined_intensities, combined_slice_ids = \
            deduplicate_cross_slice_points(
                combined_points, combined_intensities, combined_slice_ids,
                min_distance=dedup_min_distance, random_seed=random_seed)

    # Downsample to the target count if needed.
    if len(combined_points) > nPoints:
        keep = np.random.choice(len(combined_points), nPoints, replace=False)
        combined_points = combined_points[keep]
        combined_intensities = combined_intensities[keep]
        print(f"Downsampled to {nPoints} points.")

    rgb_colors = np.column_stack([combined_intensities] * 3)  # grayscale → RGB
    return (torch.from_numpy(combined_points).float(),
            torch.from_numpy(rgb_colors).float())


def _sample_slice_points(image_np, fPoints=1500, mask=None,
                         z_variation_range=1.3, random_seed=42):
    """Sample 2D points from a slice using Harris response as a probability.

    Pixels are drawn with probability proportional to their (non-negative)
    Harris corner response, restricted to ``mask``. Each kept pixel becomes an
    (x, y, z) point with a small random z so the seed cloud is not planar.

    Args:
        image_np: 2D ultrasound image.
        fPoints: number of pixels to sample.
        mask: optional bool mask of valid pixels.
        z_variation_range: width of the random z perturbation.
        random_seed: random seed.

    Returns:
        (points_3d, intensities): a (K, 3) float32 array and a (K,) array.
    """
    H, W = image_np.shape
    np.random.seed(random_seed)

    # Normalize, then use the Harris corner response as a sampling pdf.
    image_normalized = ((image_np - image_np.min())
                        / (image_np.max() - image_np.min() + 1e-8))
    harris_response = corner_harris(image_normalized, method='eps', sigma=1.5)
    prob_map = np.maximum(harris_response, 0)  # drop negative response

    mask_np = None
    if mask is not None:
        mask_np = mask.numpy() if torch.is_tensor(mask) else mask
        prob_map = prob_map * mask_np

    # Fall back to uniform sampling if there is no usable Harris signal.
    if prob_map.sum() < 1e-8:
        prob_map = np.ones_like(prob_map)
        if mask_np is not None:
            prob_map = prob_map * mask_np

    prob_flat = (prob_map / prob_map.sum()).flatten()

    y_indices, x_indices = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords = np.column_stack([y_indices.flatten(), x_indices.flatten()])

    # Sample by Harris pdf, fall back to uniform if too few non-zero pixels.
    n_sample = min(fPoints, len(coords))
    if np.count_nonzero(prob_flat) < n_sample:
        sampled_indices = np.random.choice(len(coords), size=n_sample,
                                           replace=False)
    else:
        sampled_indices = np.random.choice(len(coords), size=n_sample,
                                           replace=False, p=prob_flat)
    sampled_coords = coords[sampled_indices]

    points_3d, intensities = [], []
    for y, x in sampled_coords:
        intensity = image_np[y, x]
        if intensity > 0.01:  # skip near-black pixels
            z = (np.random.rand() - 0.5) * z_variation_range
            points_3d.append([x, y, z])
            intensities.append(intensity)

    if len(points_3d) == 0:
        return (np.zeros((0, 3), dtype=np.float32),
                np.zeros(0, dtype=np.float32))
    return (np.array(points_3d, dtype=np.float32),
            np.array(intensities, dtype=np.float32))


def deduplicate_cross_slice_points(points, intensities, slice_ids,
                                   min_distance, random_seed=42):
    """Remove points that are mutually close *and* from different slices.

    Intra-slice density is preserved (Harris-rich regions within one slice
    stay dense); only inter-slice redundancy — the same 3D region sampled by
    multiple overlapping slices — is thinned. When two cross-slice points
    collide, the brighter one is kept.

    Args:
        points: (N, 3) world coordinates.
        intensities: (N,) intensity per point.
        slice_ids: (N,) source slice id per point.
        min_distance: min allowed distance between points of different slices.
        random_seed: seed for the (bias-avoiding) processing order.

    Returns:
        (kept_points, kept_intensities, kept_slice_ids).
    """
    np.random.seed(random_seed)

    N = len(points)
    if N == 0:
        return points, intensities, slice_ids

    print(f"Cross-slice deduplication: {N} points, "
          f"min_distance={min_distance:.2f}")

    tree = cKDTree(points)
    keep_mask = np.ones(N, dtype=bool)

    # Process in random order to avoid positional bias.
    for idx in np.random.permutation(N):
        if not keep_mask[idx]:
            continue
        for neighbor_idx in tree.query_ball_point(points[idx], min_distance):
            if neighbor_idx == idx or not keep_mask[neighbor_idx]:
                continue
            # Only thin redundancy across slices; keep the brighter point.
            if slice_ids[neighbor_idx] != slice_ids[idx]:
                if intensities[neighbor_idx] > intensities[idx]:
                    keep_mask[idx] = False
                    break
                else:
                    keep_mask[neighbor_idx] = False

    kept_points = points[keep_mask]
    kept_intensities = intensities[keep_mask]
    kept_slice_ids = slice_ids[keep_mask]

    n_removed = N - len(kept_points)
    print(f"Cross-slice deduplication: removed {n_removed} redundant points "
          f"({100 * n_removed / N:.1f}%)")
    print(f"Remaining points: {len(kept_points)}")

    return kept_points, kept_intensities, kept_slice_ids
