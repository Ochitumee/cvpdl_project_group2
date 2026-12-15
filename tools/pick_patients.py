"""Choose EchoXFlow patients for the multi-patient study and split them, before seeing any result.

Rule: 3D recording linked to an LV mesh, 20-35 frames per beat, frame interval <= 0.036 s, one
recording per exam; the --n smallest downloads that were not used in Exp 5-7; then a seeded random
split into tuning and test. Run with the EchoXFlow environment.
"""
import argparse, json, random
from echoxflow import load_croissant

USED = {"exam_8d864b48907a4e1c", "exam_15c32cdd27634da1", "exam_c383e57200b6d5a0"}
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=30); ap.add_argument("--n_tune", type=int, default=9)
a = ap.parse_args()
k = "3d_brightness_mode"
R = {r.recording_id: r for r in load_croissant(root=a.root).filter(content_types=(k,))}
size = json.load(open(f"{a.root}/package_manifest.json"))["tar_bytes"]
best = {}
for r in R.values():
    for q in r.relationships:
        m = R.get(q.target_recording_id)
        if m and "lv_mesh" in m.annotations and any(p.startswith("data/3d") for p in r.array_paths):
            n, dt = m.frame_counts_by_content_type.get(k, 0), r.median_delta_time_by_content_type.get(k, 9)
            if 20 <= n <= 35 and dt <= .036 and r.exam_id not in USED:
                best.setdefault(r.exam_id, dict(exam=r.exam_id, volume=r.recording_id, mesh=m.recording_id,
                                                frames=n, dt=round(dt, 4), mb=round(size[r.exam_id] / 1e6)))
c = sorted(best.values(), key=lambda x: x["mb"])
print(len(c), "eligible;", {n: sum(x["mb"] for x in c[:n]) for n in (20, 30, 40, 60, len(c))}, "MB cumulative")
c = c[:a.n]; order = list(range(len(c))); random.Random(0).shuffle(order)
for j, i in enumerate(order):
    c[i]["group"] = "tune" if j < a.n_tune else "test"
json.dump(c, open(a.out, "w"), indent=1)
for x in c:
    print(x["group"], x["exam"], x["frames"], x["dt"], x["mb"], "MB")
