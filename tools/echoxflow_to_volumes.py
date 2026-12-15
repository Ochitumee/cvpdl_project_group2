"""Convert one EchoXFlow 3D+t recording into Cartesian volumes for the beat covered by its LV mesh.

Run with the EchoXFlow environment (Python >= 3.13), not the BIGUS one:
  ..\\EchoXFlow\\.venv\\Scripts\\python.exe tools\\echoxflow_to_volumes.py --root ..\\EchoXFlow_data \
      --volume_id recording_5dfce0e6687b9ef4 --out data\\echo4d_8d864b48

Output (<out>/):
  volumes.npz  vol   (T, X, Y, Z) uint8, isotropic, zero outside the ultrasound sector
               mask  (T, X, Y, Z) bool, left-ventricle cavity (inside the mesh)
  meshes.npz   points (T, P, 3) in voxel coordinates, faces (F, 3)
  meta.json    spacing, times, LV volume curve, ejection fraction
Axes: x = azimuth, y = depth (probe at y = 0), z = -elevation, so y is the in-plane "down"
axis and the rotation axis used by tee_to_bigus.py (the apical 4D probe axis).
"""
import argparse, json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from echoxflow import load_croissant, open_recording
from echoxflow.mesh import mesh_volume_curve_ml

from mesh_tools import mesh_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--volume_id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=0.8, help="mm per voxel")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cat = load_croissant(root=a.root)
    recs = {r.recording_id: r for r in cat.filter(content_types=("3d_brightness_mode",))}
    rec = recs[a.volume_id]
    mesh_id = next(r.target_recording_id for r in rec.relationships
                   if "lv_mesh" in recs[r.target_recording_id].annotations)
    with open_recording(rec) as s:
        st = s.load_stream("3d_brightness_mode")
        data, ts, raw = np.asarray(st.data), np.asarray(st.timestamps, float), st.metadata.raw
    if int(raw.get("stitch_beat_count", 1)) > 1:
        raise SystemExit("multi-beat stitched recording: not supported here, pick a single-beat one")
    with open_recording(recs[mesh_id]) as s:
        mesh = s.load_packed_mesh_annotation()
    g = raw["render_metadata"]
    d0, d1, wa, we = g["DepthStart"], g["DepthEnd"], g["Width"], g["ElevationWidth"]
    _, E, A, R = data.shape

    # mesh timestamps are relative to the first volume frame
    mt = ts[0] + np.asarray(mesh.timestamps, float)
    idx = np.abs(ts[None] - mt[:, None]).argmin(1)
    err = np.abs(ts[idx] - mt).max()
    print(f"{len(mt)} mesh frames -> volume frames {idx[0]}..{idx[-1]}, max time mismatch {err * 1e3:.2f} ms")

    sp = a.spacing / 1000
    hx, hz = d1 * np.sin(wa / 2), d1 * np.sin(we / 2)
    X, Y, Z = int(2 * hx / sp) + 1, int(d1 / sp) + 1, int(2 * hz / sp) + 1
    org = np.array([-(X - 1) / 2 * sp, 0.0, -(Z - 1) / 2 * sp])
    x, y, z = np.meshgrid(*(org[i] + np.arange(n) * sp for i, n in enumerate((X, Y, Z))), indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    # echoxflow.scan.spherical convention; mesh (x, y, z) -> its render frame (x, -z, y), so elevation runs along -z
    az, el = np.arctan2(x, np.sqrt(z * z + y * y)), np.arctan2(-z, y)
    ci = np.stack([(el + we / 2) / we * (E - 1), (az + wa / 2) / wa * (A - 1), (r - d0) / (d1 - d0) * (R - 1)])
    inside = np.all([(c >= 0) & (c <= n - 1) for c, n in zip(ci, (E, A, R))], axis=0)

    faces = np.asarray(mesh.frame(0).faces, int)
    vols, masks, pts = [], [], []
    for k, i in enumerate(idx):
        v = np.zeros((X, Y, Z), np.float32)
        v[inside] = map_coordinates(data[i].astype(np.float32), ci[:, inside], order=1)
        p = (np.asarray(mesh.frame(k).points, float)[:, :3] - org) / sp
        assert np.array_equal(np.asarray(mesh.frame(k).faces, int), faces), "mesh topology changes over time"
        vols.append(v.astype(np.uint8)); pts.append(p); masks.append(mesh_mask(p, faces, (X, Y, Z)))
    vols, masks, pts = np.stack(vols), np.stack(masks), np.stack(pts)

    ml = mesh_volume_curve_ml(mesh).volumes_ml
    vox_ml = masks.sum((1, 2, 3)) * a.spacing ** 3 / 1000
    ef = 100 * (ml.max() - ml.min()) / ml.max()
    np.savez_compressed(out / "volumes.npz", vol=vols, mask=masks)
    np.savez_compressed(out / "meshes.npz", points=pts.astype(np.float32), faces=faces)
    json.dump(dict(exam=rec.exam_id, volume_id=a.volume_id, mesh_id=mesh_id, spacing_mm=a.spacing,
                   shape=list(vols.shape), frames=idx.tolist(), time_s=(mt - mt[0]).tolist(),
                   lv_ml=ml.tolist(), mask_ml=vox_ml.tolist(), ef_percent=ef), open(out / "meta.json", "w"), indent=1)
    print(f"volumes {vols.shape}, sector fills {inside.mean():.0%}; LV {ml.max():.0f} -> {ml.min():.0f} ml, EF {ef:.1f}%")
    print(f"voxelised mesh vs mesh volume: max difference {np.abs(vox_ml / ml - 1).max():.2%}")


if __name__ == "__main__":
    main()
