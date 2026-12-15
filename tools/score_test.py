"""Score the test group once with docs/locked_settings.json (written before any test result existed)."""
import csv, json
import numpy as np
from scipy.stats import wilcoxon
from score_timing import ROOT, error, load, patients, phase

L = json.load(open(ROOT / "docs/locked_settings.json")); T = L["template"]
tpl = lambda c: np.interp(c["tau"], T["tau"], T["phase"])
P = patients("test"); C = [load(n, d, L["motion"]["tag"]) for n, d in P]
assert len(C) == 21 and all(C), "the whole test group must be finished first"
M = {"linear": lambda c: c["lin"], "template": tpl, "old_rule": lambda c: phase(c),
     "motion_only": lambda c: phase(c, **{**L["timing"], "mix": 0}), "final": lambda c: phase(c, **L["timing"], prior=tpl)}
E = {k: np.array([error(c, f(c)) for c in C]) for k, f in M.items()}; sv = np.array([c["sv"] for c in C])
rng = np.random.default_rng(0); B = rng.integers(0, len(C), (10000, len(C)))
for k, e in E.items():
    lo, hi = np.percentile(e[B].mean(1), [2.5, 97.5])
    print(f"{k:12s} {e.mean():5.2f}% [{lo:.2f}, {hi:.2f}]  median {np.median(e):.2f}%  worst {e.max():.1f}%  = {np.mean(e * sv / 100):.2f} ml")
for k in ("template", "linear", "motion_only"):
    d = E[k] - E["final"]; lo, hi = np.percentile(d[B].mean(1), [2.5, 97.5])
    print(f"final vs {k:12s} gain {d.mean():+.2f} points [{lo:+.2f}, {hi:+.2f}], better in {(d > 0).sum()}/{len(d)}, Wilcoxon p = {wilcoxon(d).pvalue:.4f}")
d = E["template"] - E["motion_only"]; print(f"motion_only vs template     gain {d.mean():+.2f} points, better in {(d > 0).sum()}/{len(d)}, p = {wilcoxon(d).pvalue:.4f}")
for part in ("squeeze", "fill"):
    r = {}
    for k, f in M.items():
        v = []
        for c in C:
            i = np.arange(c["T"]); m = (i > 0) & (i < c["es"]) if part == "squeeze" else i > c["es"]
            v.append(error({**c, "mid": m}, f(c)))
        r[k] = round(float(np.mean(v)), 2)
    print(part, r)
with open(ROOT / "docs/test_group_results.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["patient", "frames", "es_frame", "stroke_volume_ml"] + [f"{k}_err_pct" for k in E])
    for i, c in enumerate(C):
        w.writerow([c["name"], c["T"], c["es"], round(c["sv"], 1)] + [round(E[k][i], 2) for k in E])
