"""Single 2D ultrasound slice (image + pose) with derived world-to-probe transform."""

import torch
import numpy as np


class Slice:
    """A 2D ultrasound slice with its probe-to-world pose.

    The pose is stored as ``P2W`` (4x4 probe-to-world). Its inverse
    ``W2P`` (world-to-probe), which the renderer consumes, is derived
    from it and kept in sync: any pose change must go through
    :meth:`set_pose` so ``W2P`` is recomputed.
    """

    def __init__(self, fid, image, pose=None):
        """
        Args:
            fid (int): Frame ID.
            image (torch.Tensor): Grayscale image (H, W) in [0, 1].
            pose (torch.Tensor, optional): 4x4 probe-to-world transform.
                If None, falls back to an identity rotation with a
                small per-slice z translation so stacked slices are not
                coplanar.
        """
        self.fid = fid
        self.image = image
        self.image_cuda = image.unsqueeze(0).cuda()  # (1, H, W) on GPU
        self.H, self.W = image.shape

        self.used_in_pcd = False

        if pose is None:
            # Identity fallback with per-slice z offset to keep slices non-coplanar.
            pose = np.eye(4, dtype=np.float32)
            pose[2, 3] = fid * 0.3
            pose = torch.from_numpy(pose).float()

        self.set_pose(pose)

    def set_pose(self, pose):
        """Set the probe-to-world pose and recompute the derived transforms.

        Args:
            pose (torch.Tensor): 4x4 probe-to-world transform.
        """
        self.P2W = pose
        self._recompute_transforms()

    def _recompute_transforms(self):
        """Derive ``W2P`` (world-to-probe) from the current ``P2W``."""
        self.W2P = torch.linalg.inv(self.P2W).cuda().detach()

    def set_used_in_pcd(self, used: bool):
        """Mark whether this slice was used during initial point-cloud sampling."""
        self.used_in_pcd = used
