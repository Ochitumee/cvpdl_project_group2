"""Figures for the multi-patient study (Exp 8): error per test patient, and all 21 volume curves."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from score_timing import ROOT, error, load, patients, phase

L = json.load(open(ROOT / "docs/locked_settings.json")); T = L["template"]
tpl = lambda c: np.interp(c["tau"], T["tau"], T["phase"]); fin = lambda c: phase(c, **L["timing"], prior=tpl)
C = [load(n, d, L["motion"]["tag"]) for n, d in patients("test")]
M = [("Straight line\nin time", lambda c: c["lin"], "#8d99a6"), ("Typical heartbeat\n(no images)", tpl, "#3a7ca5"), ("Ours\n(motion + typical)", fin, "#d1495b")]
E = np.array([[error(c, f(c)) for c in C] for _, f, _ in M])
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for e in E.T: ax.plot(range(3), e, color="#ccd2d8", lw=1, zorder=1)
for i, (n, _, col) in enumerate(M):
    ax.scatter(np.full(len(C), i), E[i], s=34, color=col, zorder=2, edgecolor="white", lw=.6)
    ax.plot([i - .2, i + .2], [E[i].mean()] * 2, color=col, lw=4, zorder=3); ax.text(i + .24, E[i].mean(), f"{E[i].mean():.1f}%", va="center", fontweight="bold", fontsize=13, color=col)
ax.set_xticks(range(3), [m[0] for m in M], fontsize=11); ax.set_xlim(-.4, 2.6); ax.set_ylim(0); ax.set_ylabel("volume error (% of blood pumped per beat)")
ax.set_title("21 test patients, settings locked beforehand\n(each dot = one patient, bar = average, lower is better)", fontsize=11); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(ROOT / "docs/figures/4d_test_errors.png", dpi=130)

fig, axs = plt.subplots(3, 7, figsize=(17, 7.4))
for ax, j in zip(axs.flat, np.argsort(E[2])):
    c = C[j]; t = np.arange(c["T"]) / (c["T"] - 1); V = lambda s: np.interp(s, np.linspace(0, 1, len(c["V"])), c["V"])
    ax.plot(t, c["ref"], "--", color="#333", lw=2, label="Reference"); ax.plot(t, V(fin(c)), color="#d1495b", lw=2, label="Ours"); ax.plot(t, V(c["lin"]), color="#8d99a6", lw=1.2, label="Straight line")
    ax.set_title(f"{c['name']}: {E[2, j]:.1f}% (line {E[0, j]:.1f}%)", fontsize=9); ax.set_ylim(0, c["ref"].max() * 1.12); ax.set_xticks([]); ax.spines[["top", "right"]].set_visible(False)
axs[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle("Blood in the chamber (ml) over one heartbeat, all 21 test patients, best to worst"); fig.tight_layout(); fig.savefig(ROOT / "docs/figures/4d_test_curves.png", dpi=95)
ef = [100 * c["sv"] / c["ref"][0] for c in C]; print(f"EF range {min(ef):.0f}-{max(ef):.0f}%, frames {min(c['T'] for c in C)}-{max(c['T'] for c in C)}")
