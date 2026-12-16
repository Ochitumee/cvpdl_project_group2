"""Overlap (ml) between every pair of chambers in a render_heart.py scene, at the moments shown in the video.

  .venv\\Scripts\\python.exe tools\\check_overlap.py output/2158f461/scene.json
"""
import itertools, json, sys
import numpy as np
from scipy.ndimage import map_coordinates
from mesh_tools import mesh_mask
from render_mesh import smooth

S = json.load(open(sys.argv[1]))["chambers"]; near = lambda g, p: int(np.abs(g - p).argmin())
for c in S:
    m = json.load(open(c["data"] + "/meta.json")); B = np.load(c["model"] + "/beat_mesh.npz"); o = B["offsets"]; c["sp"], sh, c["ph"] = m["spacing_mm"], m["shape"][1:], np.array(m["phase"])
    c["off"] = np.array([(sh[0] - 1) / 2, 0, (sh[2] - 1) / 2]); J = json.load(open(c["to_ref"])) if "to_ref" in c else dict(R=np.eye(3), t_mm=[0, 0, 0]); c["R"], c["t"] = np.array(J["R"]), np.array(J["t_mm"])
    c["m"] = []
    for k in range(len(o) - 1): f = B["faces"][o[k][1]:o[k + 1][1]]; c["m"].append(mesh_mask(smooth(B["points"][o[k][0]:o[k + 1][0]].astype(float), f), f, tuple(sh)))
P = np.linspace(max(c["ph"][0] for c in S), min(c["ph"][-1] for c in S), 48, endpoint=False)
for a, b in itertools.combinations(S, 2):
    v = []
    for p in P:
        g = np.argwhere(b["m"][near(b["ph"], p)]); w = ((g - b["off"]) * b["sp"]) @ b["R"].T + b["t"]
        v.append((map_coordinates(a["m"][near(a["ph"], p)].astype(np.float32), (((w - a["t"]) @ a["R"]) / a["sp"] + a["off"]).T, order=1) > .5).sum() * b["sp"] ** 3 / 1000)
    v = np.array(v); print(f"{a['name']:16s} / {b['name']:14s} mean {v.mean():4.1f} ml, max {v.max():4.1f} ml at ECG phase {P[v.argmax()]:.2f}, above 0.5 ml in {(v > .5).mean():.0%} of the beat")
