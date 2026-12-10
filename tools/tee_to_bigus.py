"""Convert an MVAA Task-2 3D TEE volume into a BIGUS slice dataset.

Output layout (what BIGUS expects, plus extras for our extensions):
    out_dir/
      images/0000.png ...   grayscale slices
      labels/0000.png ...   leaflet label slices (0/1/2), same poses  [extra]
      poses.txt             "id + 16 row-major entries" probe-to-world 4x4
      mask.png              fan mask (pixels that contain ultrasound data)
      meta.json             sweep parameters, spacing, source files     [extra]
      labels_vis/0000.png   color overlay for viewing (only with --vis) [extra]
                            class 1 = red, class 2 = green on the ultrasound

Label PNGs store class numbers 0/1/2, so they look black in an image viewer;
use --vis (or labels_vis/) to look at them. BIGUS itself only reads images/.

World coordinates = voxel indices of the volume resampled to isotropic
`--spacing` mm, so 1 world unit == 1 pixel == `spacing` mm (BIGUS renders
in pixel units).

Sweeps
  rotational : planes rotate about a vertical axis through the volume centre,
               like a multiplane TEE probe sweeping 0-180 deg.
  parallel   : evenly spaced parallel planes (a linear sweep).

Example
  python tools/tee_to_bigus.py --us <mvaa>/t2_tee/train/train_065-US.nii.gz \
      --label <mvaa>/t2_tee/train/train_065-label.nii.gz \
      --out data/TEE_065_rot --sweep rotational --n 180
"""
import argparse, json, os
import numpy as np
import nibabel as nib
from PIL import Image
from scipy.ndimage import map_coordinates, zoom


def load_iso(path, spacing, order):
    img = nib.load(path)
    vol = np.asarray(img.dataobj)
    sp = np.array(img.header.get_zooms()[:3], dtype=float)
    vol = zoom(vol.astype(np.float32), sp / spacing, order=order)
    return vol, sp


def plane_poses(shape, sweep, n, angle_range):
    """Return (W, H, list of 4x4 probe-to-world) for the requested sweep.
    Volume axes are (x, y, z) = (0, 1, 2); y is used as the in-plane 'up' axis."""
    X, Y, Z = shape
    c = np.array([X / 2, Y / 2, Z / 2])
    up = np.array([0.0, 1.0, 0.0])
    poses = []
    if sweep == "rotational":
        W = int(min(X, Z)) - 2          # inscribed so every plane stays inside the volume
        H = int(Y)
        for th in np.deg2rad(np.linspace(0, angle_range, n, endpoint=False)):
            d = np.array([np.cos(th), 0.0, np.sin(th)])
            nrm = np.cross(d, up)
            t = c - d * W / 2 - up * H / 2
            P = np.eye(4); P[:3, 0], P[:3, 1], P[:3, 2], P[:3, 3] = d, up, nrm, t
            poses.append(P)
    else:
        W, H = int(X), int(Y)
        for k in np.linspace(1, Z - 2, n):
            P = np.eye(4); P[2, 3] = k
            poses.append(P)
    return W, H, poses


def sample(vol, P, W, H, order):
    u, v = np.meshgrid(np.arange(W), np.arange(H))           # (H, W)
    pts = np.stack([u, v, np.zeros_like(u), np.ones_like(u)], 0).reshape(4, -1)
    xyz = (P @ pts)[:3]
    out = map_coordinates(vol, xyz, order=order, mode="constant", cval=0)
    return out.reshape(H, W)


LABEL_COLORS = {1: (255, 60, 60), 2: (60, 255, 60)}   # class 1 red, class 2 green


def overlay(gray_u8, lab, alpha=0.6):
    """Grayscale slice (H, W) uint8 + label (H, W) -> RGB uint8 with colored classes."""
    rgb = np.repeat(gray_u8[..., None], 3, axis=2).astype(np.float32)
    for cls, color in LABEL_COLORS.items():
        m = lab == cls
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(color, np.float32)
    return rgb.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--us", required=True)
    ap.add_argument("--label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep", choices=["rotational", "parallel"], default="rotational")
    ap.add_argument("--n", type=int, default=180, help="number of slices")
    ap.add_argument("--angle_range", type=float, default=180.0)
    ap.add_argument("--spacing", type=float, default=0.5, help="isotropic mm per pixel")
    ap.add_argument("--vis", action="store_true",
                    help="also save color label overlays to labels_vis/ (needs --label)")
    a = ap.parse_args()
    if a.vis and not a.label:
        ap.error("--vis needs --label")

    vol, sp = load_iso(a.us, a.spacing, order=1)
    vmax = np.percentile(vol[vol > 0], 99.5) if (vol > 0).any() else 1.0
    lab = load_iso(a.label, a.spacing, order=0)[0] if a.label else None
    W, H, poses = plane_poses(vol.shape, a.sweep, a.n, a.angle_range)

    os.makedirs(f"{a.out}/images", exist_ok=True)
    if lab is not None:
        os.makedirs(f"{a.out}/labels", exist_ok=True)
    if a.vis:
        os.makedirs(f"{a.out}/labels_vis", exist_ok=True)
    valid = np.zeros((H, W), np.int32)
    with open(f"{a.out}/poses.txt", "w") as f:
        for i, P in enumerate(poses):
            im = sample(vol, P, W, H, order=1)
            valid += im > 0
            im_u8 = np.clip(im / vmax * 255, 0, 255).astype(np.uint8)
            Image.fromarray(im_u8).save(f"{a.out}/images/{i:04d}.png")
            if lab is not None:
                lab_sl = sample(lab, P, W, H, order=0).astype(np.uint8)
                Image.fromarray(lab_sl).save(f"{a.out}/labels/{i:04d}.png")
                if a.vis:
                    Image.fromarray(overlay(im_u8, lab_sl)).save(f"{a.out}/labels_vis/{i:04d}.png")
            f.write(f"{i} " + " ".join(f"{x:.6f}" for x in P.reshape(-1)) + "\n")

    mask = valid >= max(1, int(0.05 * len(poses)))   # pixel holds data in >=5% of slices
    Image.fromarray((mask * 255).astype(np.uint8)).save(f"{a.out}/mask.png")
    json.dump(dict(us=os.path.abspath(a.us), label=a.label and os.path.abspath(a.label),
                   orig_spacing=sp.tolist(), spacing_mm=a.spacing, iso_shape=list(vol.shape),
                   sweep=a.sweep, n=a.n, angle_range=a.angle_range, W=W, H=H),
              open(f"{a.out}/meta.json", "w"), indent=2)
    print(f"wrote {len(poses)} slices {W}x{H} to {a.out}; mask covers {mask.mean():.1%}")


if __name__ == "__main__":
    main()
