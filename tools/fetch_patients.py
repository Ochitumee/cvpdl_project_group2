"""Download the exams listed in data/patients.json one by one, keep only the 3D recording and its mesh, convert.

Run with the EchoXFlow environment: python tools/fetch_patients.py <EchoXFlow_data folder> <this repo> (absolute paths).
"""
import json, os, shutil, subprocess, sys, tarfile
root, repo = sys.argv[1], sys.argv[2]
P = json.load(open(f"{repo}/data/patients.json")); P.sort(key=lambda x: x["group"] != "tune")
for x in P:
    out = f"{repo}/data/mp/{x['exam'][5:13]}"
    if os.path.exists(out + "/meta.json"): continue
    keep = tuple(f"exams/{x['exam']}/{r}.zarr" for r in (x["volume"], x["mesh"]))
    tmp = f"{root}/_tmp"; tar = f"{root}/_tmp.tar"; size = json.load(open(f"{root}/package_manifest.json"))["tar_bytes"][x["exam"]]
    for attempt in range(3):
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            subprocess.run(["curl", "-sL", "--fail", "-o", tar, f"https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/resolve/main/exams/{x['exam']}.tar"], check=True)
            assert os.path.getsize(tar) == size, "incomplete download"
            with tarfile.open(tar) as t:
                names = [m for m in t if m.name.startswith(keep)]; links = [m for m in names if m.islnk() or m.issym()]
                for m in names: t.extract(m, tmp, filter="data")          # random access: links resolve to their data
            for k in keep:
                dst = f"{root}/{k}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.move(f"{tmp}/{k}", dst)
            v = json.load(open(f"{root}/{keep[0]}/data/3d_brightness_mode/.zarray")); need = 1
            for n, c in zip(v["shape"], v["chunks"]): need *= -(-n // c)
            have = sum(not f.startswith(".") for _, _, fs in os.walk(f"{root}/{keep[0]}/data/3d_brightness_mode") for f in fs)
            print(x["exam"][5:13], "links", len(links), "image chunks", have, "of", need, flush=True)
            break
        except Exception as e: print("retry", x["exam"], repr(e)[:200], flush=True)
    if os.path.exists(tar): os.remove(tar)
    r = subprocess.run([sys.executable, "tools/echoxflow_to_volumes.py", "--root", root, "--volume_id", x["volume"], "--out", out], cwd=repo, capture_output=True, text=True)
    print(x["group"], out[-8:], "OK" if r.returncode == 0 else "FAILED " + (r.stderr.strip().splitlines() or ["?"])[-1], flush=True)
