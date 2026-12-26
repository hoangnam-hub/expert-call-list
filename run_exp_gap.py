"""Experiment 2: what is lost by comparing separate intervals?  Ratio R/s of the reversal radius to the separation
radius of the leader against its most dangerous rival, on 300 random panels (m = 6, n = 4, N = 100)."""
import json
import numpy as np
from scipy.stats import spearmanr
from fast import *

rng = np.random.default_rng(31); rows = []
while len(rows) < 300:
    A, W = random_panel(rng, 6, 4, 100, alpha=float(rng.choice([0.5, 1.0, 3.0])))
    b = shares(A, W); i = int(b.argmax()); d1 = dist_L(A, W, i)
    if not np.isfinite(d1).all() or np.sort(b)[-2] == b[i]: continue
    best = None
    for k in range(len(A)):
        if k == i: continue
        d2 = dist_B(A, W, k)
        if not np.isfinite(d2).any(): continue              # rival can never be first
        R = reversal_radius(d1, d2)
        if best is None or R < best[1]: best = (separation_radius(d1, d2), R, k)
    if best is None or best[0] <= 1e-9: continue
    s, R, k = best
    rows.append((s, R, d1.mean(), b[i] - b[k], np.abs(W - W.mean(0)).sum(1).mean(), np.median(d1[d1 > 0])))
r = np.array(rows); q = r[:, 1] / r[:, 0]
print("300 panels: R/s min %.3f, quartiles %.3f %.3f %.3f, 90%% %.3f, max %.3f; share with R/s = 1: %.3f; share above 1.25: %.3f"
      % (q.min(), *np.quantile(q, [.25, .5, .75, .9]), q.max(), (q < 1 + 1e-9).mean(), (q > 1.25).mean()))
print("share of panels in which the reversal radius equals the extinction radius E: %.3f" % np.isclose(r[:, 1], r[:, 2]).mean())
for j, name in ((3, "nominal lead over the rival"), (4, "disagreement of the experts"), (5, "median distance of the leader's supporters to the boundary")):
    rho, p = spearmanr(r[:, j], q); t = np.quantile(r[:, j], [1 / 3, 2 / 3]); g = np.digitize(r[:, j], t)
    print("%-62s Spearman %.2f (p = %.3g); mean R/s by tertile: %.3f %.3f %.3f" % (name, rho, p, *[q[g == u].mean() for u in range(3)]))
json.dump({"s": r[:, 0].tolist(), "R": r[:, 1].tolist(), "lead": r[:, 3].tolist()}, open("exp_gap.json", "w"))
