"""Leave-one-patient-out comparison of timing models on the tuning group (cached tracks, seconds)."""
import itertools
import numpy as np
from score_timing import error, load, patients, phase, template

TAGS = ["base", "coarse", "fine", "blurry", "sharp"]
G = [.4, .5, .6, .7, .8, .9, 1.0, 1.15, 1.3]
W = [0., .25, .5, .75, 1.]


def grid(mixes):
    return [dict(w=w, gamma_in=a, gamma_out=b, mix=m) for w, a, b, m in itertools.product(W, G, G, mixes)]


FAM = {"raw": [dict()], "weight": [dict(w=w) for w in W], "gamma": grid([0.]),
       "gamma+template": grid([0., .25, .5, .75, 1.])}


def table(cs, prior_of, params):
    """errors[param, patient]; prior_of(i) is the template built without patient i."""
    return np.array([[error(c, phase(c, **p, prior=prior_of(i))) for i, c in enumerate(cs)] for p in params])


def main():
    P = patients("tune"); C = {t: [load(n, d, t) for n, d in P] for t in TAGS}; n = len(P)
    base = C["base"]; loo = [template([c for j, c in enumerate(base) if j != i]) for i in range(n)]
    lin = np.array([error(c, c["lin"]) for c in base]); tpl = np.array([error(c, loo[i](c)) for i, c in enumerate(base)])
    print(f"{n} patients, error in % of stroke volume\nlinear    {lin.mean():.2f}\ntemplate  {tpl.mean():.2f}  (leave-one-out)")
    for fam, params in FAM.items():
        E = np.stack([table(C[t], lambda i: loo[i], params) for t in TAGS])          # tag, param, patient
        flat = E.reshape(-1, n); cv = []
        for i in range(n):
            k = np.delete(flat, i, 1).mean(1).argmin(); cv.append(flat[k, i])
        cv = np.array(cv); k = flat.mean(1).argmin()
        print(f"\n{fam:15s} leave-one-out {cv.mean():.2f} | better than linear {int((cv < lin).sum())}/{n}, than template {int((cv < tpl).sum())}/{n}")
        print(f"   best overall {flat[k].mean():.2f}: {TAGS[k // len(params)]} {params[k % len(params)]}")
        print("   best per motion setting:", {t: round(float(E[j].mean(1).min()), 2) for j, t in enumerate(TAGS)})
    print("\nimage match (blurred MSE x1e4, lower = better):", {t: round(1e4 * np.mean([c["err"] for c in C[t]]), 2) for t in TAGS})


if __name__ == "__main__":
    main()
