"""Display copy of a chamber that stops at its neighbour (separate recordings can overlap slightly after alignment).
The scored result and beat.csv are not changed.

  python tools/yield_mesh.py <scene.json> <index of the chamber that yields> <index of its neighbour> <output folder>
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from mesh_tools import mesh_mask, push_out, sdf
from render_mesh import smooth

S = json.load(open(sys.argv[1]))["chambers"]; a, b = S[int(sys.argv[2])], S[int(sys.argv[3])]; out = Path(sys.argv[4]); out.mkdir(exist_ok=True)
for c in (a, b):
    m = json.load(open(c["data"] + "/meta.json")); c["sp"], c["sh"], c["ph"], c["B"] = m["spacing_mm"], m["shape"][1:], np.array(m["phase"]), np.load(c["model"] + "/beat_mesh.npz")
    c["off"] = np.array([(c["sh"][0] - 1) / 2, 0, (c["sh"][2] - 1) / 2]); J = json.load(open(c["to_ref"])) if "to_ref" in c else dict(R=np.eye(3), t_mm=[0, 0, 0]); c["R"], c["t"] = np.array(J["R"]), np.array(J["t_mm"])
get = lambda c, k: (c["B"]["points"][slice(*c["B"]["offsets"][k:k + 2, 0])].astype(float), c["B"]["faces"][slice(*c["B"]["offsets"][k:k + 2, 1])]); P = []
for k in range(len(a["ph"])):
    v, f = get(b, int(np.abs(b["ph"] - a["ph"][k]).argmin())); sd = sdf(mesh_mask(smooth(v, f), f, (b["sh"][0], b["sh"][1] + 40, b["sh"][2]))); v, f = get(a, k)
    w = ((((smooth(v, f) - a["off"]) * a["sp"]) @ a["R"].T + a["t"] - b["t"]) @ b["R"]) / b["sp"] + b["off"]; w = push_out(w, sd, 1.)
    P.append(((((w - b["off"]) * b["sp"]) @ b["R"].T + b["t"] - a["t"]) @ a["R"]) / a["sp"] + a["off"])
np.savez_compressed(out / "beat_mesh.npz", points=np.concatenate(P).astype(np.float32), faces=a["B"]["faces"], offsets=a["B"]["offsets"]); shutil.copy(a["model"] + "/beat.csv", out / "beat.csv")
