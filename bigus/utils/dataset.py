"""Dataset construction for BIGUS.

Builds :class:`Slice` objects from an image directory plus poses, splits
them into train/eval sets, applies optional pose jitter, and computes
dataset-level statistics.
"""

import os

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from utils.slice import Slice
from utils.data_io import read_poses


def create_slices(frames_path, poses=None, train_ratio=0.8, random_seed=42,
                  slice_mode='all', pose_jitter_deg=5.0,
                  split='random', n_train_views=0):
    """Build train/eval Slice sets from a directory of slice images.

    Args:
        frames_path: directory of slice images (.png/.jpg/.jpeg).
        poses: optional list of 4x4 pose matrices, one per slice.
        train_ratio: fraction of slices used for training.
        random_seed: seed for the reproducible train/eval split.
        slice_mode: slice-selection strategy:
            'all'         — use every slice;
            'every_other' — keep every other slice (50% density);
            'jitter'      — every_other + random pose jitter.
        pose_jitter_deg: max jitter angle in degrees ('jitter' mode only).
        split: 'random' (train_ratio random split) or 'even' (n_train_views
            evenly spaced slices in file order for training, the rest for eval).
        n_train_views: number of training slices for split='even'.

    Returns:
        (train_slices, eval_slices): two lists of Slice objects;
        train_slices is sorted by fid.
    """
    slice_files = sorted(f for f in os.listdir(frames_path)
                         if f.endswith(('.png', '.jpg', '.jpeg')))
    transform = ToTensor()

    slices = []
    for i, file_name in enumerate(slice_files):
        image = Image.open(os.path.join(frames_path, file_name)).convert('L')
        image_tensor = transform(image).squeeze(0)  # drop channel dim
        pose = poses[i] if poses is not None and i < len(poses) else None
        slices.append(Slice(fid=i, image=image_tensor, pose=pose))

    # ── Slice-selection mode ──
    if slice_mode in ('every_other', 'jitter'):
        slices = slices[::2]
        print(f"Slice mode '{slice_mode}': selected {len(slices)} slices (every other).")

    if slice_mode == 'jitter' and poses is not None:
        slices = _apply_pose_jitter(slices, pose_jitter_deg, random_seed)
        print(f"Applied ±{pose_jitter_deg}° pose jitter to {len(slices)} slices.")

    # ── Evenly spaced sparse-view partition ──
    if split == 'even':
        n = len(slices)
        if not 0 < n_train_views <= n:
            raise ValueError(f"split='even' needs 0 < n_train_views <= {n}, got {n_train_views}")
        train_idx = set(np.round(np.linspace(0, n, n_train_views, endpoint=False)).astype(int).tolist())
        train_slices = [s for i, s in enumerate(slices) if i in train_idx]
        eval_slices = [s for i, s in enumerate(slices) if i not in train_idx]
        print(f"Even split: {len(train_slices)} training views (every ~{n / n_train_views:.1f} slices), "
              f"{len(eval_slices)} held-out.")
        return train_slices, eval_slices
    if split != 'random':
        raise ValueError(f"unknown split '{split}'")

    # ── Reproducible train/eval partition ──
    np.random.seed(random_seed)
    indices = np.arange(len(slices))
    np.random.shuffle(indices)

    n_train = int(len(slices) * train_ratio)
    train_slices = [slices[i] for i in indices[:n_train]]
    eval_slices = [slices[i] for i in indices[n_train:]]

    train_slices.sort(key=lambda s: s.fid)
    return train_slices, eval_slices


def load_validation_slices(val_dir):
    """Load every slice from a validation directory (no train/eval split).

    The directory must contain ``images/`` and may contain ``poses.txt``.

    Args:
        val_dir: path to the validation dataset.

    Returns:
        list[Slice]: all slices, sorted by fid.
    """
    frames_path = os.path.join(val_dir, "images")
    poses_path = os.path.join(val_dir, "poses.txt")

    poses = read_poses(poses_path) if os.path.exists(poses_path) else None

    slice_files = sorted(f for f in os.listdir(frames_path)
                         if f.endswith(('.png', '.jpg', '.jpeg')))
    transform = ToTensor()

    slices = []
    for i, file_name in enumerate(slice_files):
        image = Image.open(os.path.join(frames_path, file_name)).convert('L')
        image_tensor = transform(image).squeeze(0)
        pose = poses[i] if poses is not None and i < len(poses) else None
        slices.append(Slice(fid=i, image=image_tensor, pose=pose))

    slices.sort(key=lambda s: s.fid)
    return slices


def _apply_pose_jitter(slices, max_angle_deg, random_seed=42):
    """Apply random rotation jitter to slice poses (probe-wobble simulation).

    A small random rotation (uniform in ±max_angle_deg about each axis) is
    composed onto each slice's probe-to-world pose. The jittered pose is
    committed via :meth:`Slice.set_pose` so the derived ``W2P`` transform is
    recomputed.

    Args:
        slices: list[Slice].
        max_angle_deg: maximum jitter angle in degrees, per axis.
        random_seed: seed for reproducibility.

    Returns:
        The same list, with poses jittered in place.
    """
    rng = np.random.RandomState(random_seed + 9999)  # offset to avoid seed collision
    max_rad = np.deg2rad(max_angle_deg)

    for s in slices:
        rx, ry, rz = rng.uniform(-max_rad, max_rad, size=3)
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(rx), -np.sin(rx)],
                       [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                       [0, 1, 0],
                       [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                       [np.sin(rz), np.cos(rz), 0],
                       [0, 0, 1]])
        R_jitter = Rz @ Ry @ Rx

        pose_np = np.array(s.P2W, dtype=np.float32)
        pose_np[:3, :3] = R_jitter @ pose_np[:3, :3]
        s.set_pose(torch.from_numpy(pose_np))

    return slices


def shuffle_slices(slices, seed=42):
    """Return a new list of slices shuffled with a fixed seed."""
    np.random.seed(seed)
    indices = np.arange(len(slices))
    np.random.shuffle(indices)
    return [slices[i] for i in indices]


def compute_mean_gt_intensity(slices, mask=None):
    """Mean ground-truth pixel intensity across all given slices.

    Only pixels inside ``mask`` are counted when a mask is given. The result
    feeds the analytic Beer-Lambert scale γ* = −ln(1 − mean_GT).

    Args:
        slices: list[Slice].
        mask: optional bool tensor (H, W).

    Returns:
        float: mean intensity (0.1 fallback if there are no pixels).
    """
    total_sum = 0.0
    total_count = 0
    for s in slices:
        img = s.image  # (H, W) in [0, 1]
        pixels = img[mask.bool()] if mask is not None else img.flatten()
        total_sum += pixels.sum().item()
        total_count += pixels.numel()

    if total_count == 0:
        return 0.1  # safe fallback
    return total_sum / total_count
