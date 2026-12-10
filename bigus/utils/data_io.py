"""File and data I/O for BIGUS.

Reading probe poses and fan masks, reading/writing point-cloud PLY files,
and inspecting checkpoint metadata.
"""

import os

import numpy as np
import torch
from PIL import Image

# Open3D is only needed for --usePrevPCD; gated as optional. The env-var
# prevents an Open3D comm error in non-Jupyter contexts.
os.environ['OPEN3D_DISABLE_JUPYTER'] = '1'
try:
    import open3d as o3d
except Exception:
    o3d = None


def read_poses(file_path):
    """Read probe-to-world poses from a text file.

    Each line is an ``id`` followed by the 16 row-major entries of a 4x4
    matrix. Lines without exactly 17 whitespace-separated values are skipped.

    Args:
        file_path: path to ``poses.txt``.

    Returns:
        list[torch.Tensor]: one 4x4 float32 tensor per valid line.
    """
    poses = []
    with open(file_path, 'r') as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            if len(values) != 17:
                continue
            matrix = torch.from_numpy(
                np.array(values[1:]).reshape(4, 4).astype(np.float32))
            poses.append(matrix)
    return poses


def read_mask(file_path):
    """Read a binary fan/sector mask from a .png file.

    Args:
        file_path: path to the mask image.

    Returns:
        torch.Tensor: bool tensor (H, W), True inside the anatomy sector.
    """
    mask_image = Image.open(file_path).convert('L')
    mask_array = np.array(mask_image) > 128
    return torch.from_numpy(mask_array).bool()


def write_pcd_ply(file_path, points, colors):
    """Write a colored point cloud to an ASCII PLY file.

    Args:
        file_path: destination path (parent directories are created).
        points: (N, 3) array/tensor of world coordinates.
        colors: (N, 3) array/tensor of RGB values in [0, 1].
    """
    # Guard against bare-filename case; os.makedirs("") raises.
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(file_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for i in range(len(points)):
            x, y, z = points[i].tolist()
            r, g, b = colors[i].tolist()
            f.write(f"{x:.6f} {y:.6f} {z:.6f} "
                    f"{int(r * 255)} {int(g * 255)} {int(b * 255)}\n")


def load_pcd_ply(file_path):
    """Load a point cloud previously saved by :func:`write_pcd_ply`.

    Args:
        file_path: path to the PLY file.

    Returns:
        (points, colors): two float32 tensors of shape (N, 3).

    Raises:
        RuntimeError: if Open3D is not installed.
    """
    if o3d is None:
        raise RuntimeError(
            "Open3D is required to load a saved point cloud (--usePrevPCD). "
            "Install open3d, or run without --usePrevPCD to rebuild the cloud.")
    print(f"Loading initial point cloud from {file_path}")
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    return torch.from_numpy(points).float(), torch.from_numpy(colors).float()


def get_checkpoint_info(checkpoint_path):
    """Read summary metadata from a checkpoint without using its weights.

    Args:
        checkpoint_path: path to a ``model_epoch_NNN.pth`` file.

    Returns:
        dict of metadata, or None if the file is missing or unreadable.
    """
    if not os.path.exists(checkpoint_path):
        return None
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        return {
            'path': checkpoint_path,
            'epoch': checkpoint.get('epoch', 'unknown'),
            'avg_loss': checkpoint.get('avg_loss'),
            'avg_psnr': checkpoint.get('avg_psnr'),
            'eval_loss': checkpoint.get('eval_loss'),
            'eval_psnr': checkpoint.get('eval_psnr'),
            'timestamp': checkpoint.get('timestamp'),
            'has_optimizer': 'optimizer_state_dict' in checkpoint,
            'file_size_mb': os.path.getsize(checkpoint_path) / (1024 * 1024),
        }
    except Exception as e:
        print(f"Error reading checkpoint info from {checkpoint_path}: {e}")
        return None
