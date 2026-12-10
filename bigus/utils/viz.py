"""In-training side-by-side GT/rendered PNG (triggered by --save_renders).

The richer post-training triptychs + video live in :mod:`trainer.evaluation`.
"""

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_render(rendered_image, gt_image, fname, mode="train", output_dir="./output"):
    """Save a side-by-side ground-truth/rendered comparison PNG.

    Args:
        rendered_image, gt_image: tensors of shape (H, W) or (1, H, W).
        fname: PNG file name.
        mode: subdirectory under ``output_dir``.
        output_dir: base output directory.
    """
    if rendered_image.dim() == 3:
        rendered_image = rendered_image.squeeze(0)
    if gt_image.dim() == 3:
        gt_image = gt_image.squeeze(0)

    rendered_np = rendered_image.detach().cpu().clamp(0.0, 1.0).numpy()
    gt_np = gt_image.detach().cpu().clamp(0.0, 1.0).numpy()
    combined = np.concatenate([gt_np, rendered_np], axis=1)

    plt.figure(figsize=(10, 5))
    plt.imshow(combined, cmap='gray')
    plt.axis('off')
    plt.title('Left: Ground Truth | Right: Rendered')

    dir_path = os.path.join(output_dir, mode)
    os.makedirs(dir_path, exist_ok=True)
    plt.savefig(os.path.join(dir_path, fname), bbox_inches='tight', pad_inches=0)
    plt.close()
