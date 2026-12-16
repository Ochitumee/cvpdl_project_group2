"""Like echoxflow_to_volumes.py, for any chamber with a 3D mesh (left/right ventricle, left atrium).

Two things differ for the right ventricle: the mesh topology changes over time, and the recording can be stored as
strips, one per heartbeat (frame_locations 1..n along elevation). Strips are joined at equal time after the QRS,
using the mesh's own beat and the ones before it. Checked on exam_2158f461: order 1, 2, 3, 4 and unflipped axes
give both the smoothest seams and the best agreement between mesh and walls.

  python tools/chamber_to_volumes.py <exam folder> <mesh recording id> <out>      (EchoXFlow environment)
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import zarr
from scipy.ndimage import map_coordinates
from mesh_tools import mesh_mask

exam, mid, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); spacing = .8
m = zarr.open(glob.glob(f"{exam}/{mid}*.zarr")[0], mode="r"); man = dict(m.attrs)["recording_manifest"]
vid = man["linked_volume"]["linked_recording"]["recording_id"]; g = zarr.open(f"{exam}/{vid}.zarr", mode="r")
name = man["linked_mesh_sequences"][0]["semantic_id"]; A = lambda k: np.asarray(m[f"annotations/{name}/{k}"])     # _1 = closed surface
P, po, F, fo = A("point_values").astype(float), A("point_frame_offsets"), A("face_values").astype(int), A("face_frame_offsets")
V, ts, q = g["data/3d_brightness_mode"], np.asarray(g["timestamps/3d_brightness_mode"]), np.asarray(g["timestamps/ecg_qrs_trigger_times"])
tm = np.asarray(m[f"timestamps/{name}"], float)
if man["linked_mesh_sequences"][0]["timestamp_reference"] == "volume_relative": tm = tm + ts[0]
loc = "coordinates/3d_brightness_mode_frame_locations"; loc = np.asarray(g[loc]) if loc in g else None
beat = np.searchsorted(q, ts, side="right") - 1; G = dict(g.attrs)["recording_manifest"]["sectors"][0]["geometry"]

def frame(t):
    if loc is None: return np.asarray(V[int(np.abs(ts - t).argmin())], np.float32)
    b0 = np.searchsorted(q, t, side="right") - 1; s = []
    for l in np.unique(loc):
        b = next(b for b in range(b0, -1, -1) if ((beat == b) & (loc == l)).sum() > 10); i = np.flatnonzero((beat == b) & (loc == l))
        s.append(np.asarray(V[int(i[np.abs(ts[i] - q[b] - (t - q[b0])).argmin()])], np.float32))
    return np.concatenate(s, 0)

d0, d1, wa, we = G["DepthStart"], G["DepthEnd"], G["Width"], G["ElevationWidth"]; sp = spacing / 1000
hx, hz = d1 * np.sin(wa / 2), d1 * np.sin(we / 2); X, Y, Z = int(2 * hx / sp) + 1, int(d1 / sp) + 1, int(2 * hz / sp) + 1
org = np.array([-(X - 1) / 2 * sp, 0., -(Z - 1) / 2 * sp]); x, y, z = np.meshgrid(*(org[i] + np.arange(n) * sp for i, n in enumerate((X, Y, Z))), indexing="ij")
r = np.sqrt(x * x + y * y + z * z); az, el = np.arctan2(x, np.sqrt(z * z + y * y)), np.arctan2(-z, y); E, AZ, R = frame(tm[0]).shape
ci = np.stack([(el + we / 2) / we * (E - 1), (az + wa / 2) / wa * (AZ - 1), (r - d0) / (d1 - d0) * (R - 1)])
inside = np.all([(c >= 0) & (c <= n - 1) for c, n in zip(ci, (E, AZ, R))], 0); vols, masks, ml, seen = [], [], [], []
for k, t in enumerate(tm):
    v = np.zeros((X, Y, Z), np.float32); v[inside] = map_coordinates(frame(t), ci[:, inside], order=1); p, f = P[po[k]:po[k + 1]], F[fo[k]:fo[k + 1]]
    a, b, c = (p[f[:, i]] for i in range(3)); ml.append(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6 * 1e6)
    M = mesh_mask((p - org) / sp, f, (X, Y, Z)); vols.append(v.astype(np.uint8)); masks.append(M); seen.append((M & inside).sum() / M.sum())
vols, masks, ml = np.stack(vols), np.stack(masks), np.array(ml); vox = masks.sum((1, 2, 3)) * spacing ** 3 / 1000; h = np.searchsorted(q, tm[0] + .05) - 1
np.savez_compressed(out / "volumes.npz", vol=vols, mask=masks)
json.dump(dict(exam=Path(exam).name, volume_id=vid, mesh_id=mid, chamber=name, spacing_mm=spacing, shape=list(vols.shape), time_s=(tm - tm[0]).tolist(), phase=((tm - q[h]) / (q[h + 1] - q[h])).tolist() if h + 1 < len(q) else None,
               lv_ml=ml.tolist(), mask_ml=vox.tolist(), in_sector=seen, ef_percent=100 * (ml.max() - ml.min()) / ml.max()), open(out / "meta.json", "w"), indent=1)
print(name, vols.shape, f"{ml.max():.0f} -> {ml.min():.0f} ml, change {100 * (1 - ml.min() / ml.max()):.1f}%, smallest at frame {ml.argmin()}, largest at {ml.argmax()}; voxel error {np.abs(vox / ml - 1).max():.2%}; chamber inside the cone {min(seen):.0%}-{max(seen):.0%}")
