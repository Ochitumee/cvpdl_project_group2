"""Score the locked Gaussian-free tracker against our locked method on the 21 test patients."""
import csv, json
import numpy as np
from scipy.stats import wilcoxon
from score_timing import ROOT, error, load, patients, phase

L, B = (json.load(open(ROOT / f"docs/{f}.json")) for f in ("locked_settings", "locked_baseline")); t = L["template"]
tpl = lambda c: np.interp(c["tau"], t["tau"], t["phase"]); P = patients("test")
G, R = ([load(n, d, k) for n, d in P] for k in (L["motion"]["tag"], B["tag"])); assert len(R) == 21 and all(G) and all(R)
E = {"ours": [error(c, phase(c, **L["timing"], prior=tpl)) for c in G], "tracking": [error(c, phase(c, **B["timing"], prior=tpl)) for c in R],
     "ours, motion only": [error(c, phase(c, **{**L["timing"], "mix": 0})) for c in G], "tracking, motion only": [error(c, phase(c, **{**B["timing"], "mix": 0})) for c in R],
     "typical heartbeat": [error(c, tpl(c)) for c in G], "straight line": [error(c, c["lin"]) for c in G]}
E = {k: np.array(v) for k, v in E.items()}; sv = np.array([c["sv"] for c in G]); b = np.random.default_rng(0).integers(0, 21, (10000, 21))
for k, e in E.items():
    lo, hi = np.percentile(e[b].mean(1), [2.5, 97.5]); print(f"{k:22s} {e.mean():5.2f}% [{lo:.2f}, {hi:.2f}]  median {np.median(e):.2f}  worst {e.max():.1f}  {np.mean(e * sv / 100):.2f} ml")
for x, y in (("tracking", "ours"), ("tracking, motion only", "ours, motion only"), ("typical heartbeat", "tracking")):
    d = E[x] - E[y]; lo, hi = np.percentile(d[b].mean(1), [2.5, 97.5])
    print(f"{y} better than {x} by {d.mean():+.2f} points [{lo:+.2f}, {hi:+.2f}], in {(d > 0).sum()}/21, p = {wilcoxon(d).pvalue:.4f}")
with open(ROOT / "docs/test_baseline_results.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["patient"] + list(E)); [w.writerow([c["name"]] + [round(E[k][i], 2) for k in E]) for i, c in enumerate(G)]
