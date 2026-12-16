"""Tune and lock the Gaussian-free tracker exactly like ours (same timing family, leave-one-patient-out)."""
import datetime, json
import numpy as np
from score_timing import ROOT, error, load, patients, phase, template
from tune_timing import FAM, TAGS, table

REG = {"r16": "spacing=16,steps=60", "r10": "spacing=10,steps=60", "r7": "spacing=7,steps=60", "r16stiff": "spacing=16,steps=60,smooth=2e-4",
       "r16ncc": "spacing=16,steps=60,loss=1,smooth=1e-3", "r10ncc": "spacing=10,steps=60,loss=1,smooth=1e-3", "r16nccstiff": "spacing=16,steps=60,loss=1,smooth=1e-2",
       "r16pair": "spacing=16,steps=60,mode=1", "r16mix": "spacing=16,steps=60,mode=2"}


def main():
    P = patients("tune"); n = len(P); base = [load(k, d, "base") for k, d in P]
    loo = [template([c for j, c in enumerate(base) if j != i]) for i in range(n)]; best = {}
    for who, tags in (("Gaussians (ours)", TAGS), ("standard tracking", list(REG))):
        C = {t: [load(k, d, t) for k, d in P] for t in tags}; assert all(all(v) for v in C.values()), "tuning runs are not finished"
        for fam in ("gamma", "gamma+template"):
            params = FAM[fam]; E = np.stack([table(C[t], lambda i: loo[i], params) for t in tags]).reshape(-1, n)
            cv = np.array([E[np.delete(E, i, 1).mean(1).argmin(), i] for i in range(n)]); k = E.mean(1).argmin()
            best[who, fam] = tags[k // len(params)], params[k % len(params)]
            print(f"{who:18s} {'+ typical heartbeat' if 'temp' in fam else 'motion only':20s} leave-one-out {cv.mean():.2f}%  best {E[k].mean():.2f}%: {best[who, fam]}")
        print("   raw track from the fullest frame:", {t: round(float(np.mean([error(c, phase(c, w=1.)) for c in C[t]])), 2) for t in tags})
    tag, timing = best["standard tracking", "gamma+template"]; f = ROOT / "docs/locked_baseline.json"
    assert not f.exists(), "already locked"
    json.dump({"locked_at": datetime.datetime.now().isoformat(timespec="seconds"), "config": f"{tag}:{REG[tag]}", "tag": tag, "timing": timing,
               "plan": "Run once on the 21 test patients. Main comparison: our locked method vs this tracker with its own tuned timing and the same typical heartbeat (docs/locked_settings.json), "
                       "mean error in % of stroke volume on frames that were not outlined, paired Wilcoxon (two-sided). Also report both without the typical heartbeat (mix 0). Report whatever comes out."}, open(f, "w"), indent=1)
    print("locked", f.read_text()[:300])


if __name__ == "__main__":
    main()
