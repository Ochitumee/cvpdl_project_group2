"""Non-learned baseline for sparse-view slice synthesis.

Predicts a held-out slice from the two nearest *training* slices of the same
sweep, without any 3D model:

* rotational sweep (tee_to_bigus.py --sweep rotational, 0-180 deg):
  every plane contains the rotation axis, so pixel (u, v) at angle theta and
  pixel (u, v) at angle theta' lie on the same circle around the axis.
  We blend that pixel linearly in angle. A plane at theta + 180 deg is the
  plane at theta mirrored (u -> W - u), which closes the loop.
* parallel sweep: blend linearly in slice position (no wrap-around).

Modes: "linear" (angle-weighted blend) or "nearest" (copy the closest view).
"""
import numpy as np


def mirror(img):
    """Image of the same plane seen from theta + 180 deg: pixel u <- pixel W - u."""
    out = np.zeros_like(img)
    out[:, 1:] = img[:, :0:-1]
    return out


def predict(train_imgs, j, n_all, sweep="rotational", mode="linear"):
    """Predict slice j.

    Args:
        train_imgs: dict {slice index -> (H, W) float image} of training slices.
        j: index of the slice to predict (0 <= j < n_all).
        n_all: total number of slices in the sweep.
        sweep: "rotational" (0-180 deg, wraps with mirroring) or "parallel".
        mode: "linear" or "nearest".
    """
    cands = []  # (position, image)
    for t, im in train_imgs.items():
        cands.append((t, im))
        if sweep == "rotational":
            cands.append((t - n_all, mirror(im)))
            cands.append((t + n_all, mirror(im)))
    left = max((c for c in cands if c[0] <= j), key=lambda c: c[0], default=None)
    right = min((c for c in cands if c[0] >= j), key=lambda c: c[0], default=None)
    if left is None:
        return right[1].copy()
    if right is None or right[0] == left[0]:
        return left[1].copy()
    w = (j - left[0]) / (right[0] - left[0])
    if mode == "nearest":
        return (left if w <= 0.5 else right)[1].copy()
    return (1 - w) * left[1] + w * right[1]
