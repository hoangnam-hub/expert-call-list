"""Allowances proportional to inconsistency, in points of weight (table of the article)."""
import csv, numpy as np
from fast import *
from callback import *
pt = 50.0; C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
xi = np.array([float(r["ksi"]) for r in csv.DictReader(open("weights_vanroekel2017.csv"))]); order = np.argsort(-xi, kind="stable")
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]
for name, x0 in (("xi0 = 0.01", .01), ("xi0 = 0.05", .05), ("xi0 = mean", xi.mean()), ("equal allowances", None)):
    kap = np.ones(N) if x0 is None else (xi + x0) / (xi + x0).mean()
    e1 = d1 / kap; eB = [x / kap for x in dB]; lead = lambda S: min(margin(e1, eB[k], S) for k in range(m) if k != g)
    print(name, "allowances %.2f to %.2f" % (kap.min(), kap.max()), "no call %.3f" % (pt * lead([])))
    for K in (5, 10, 20):
        S = best_callback(e1, eB[l], K)[1]; S_ = best_callback(d1, dB[l], K)[1]
        print("  K %2d  rule with allowances %.3f (%+.0f%%)  least consistent %.3f (%+.0f%%)  rule ignoring xi %.3f  common with least consistent %d  common with the plain rule %d" % (K, pt * lead(S), 100 * (lead(S) / lead([]) - 1), pt * lead(order[:K]), 100 * (lead(order[:K]) / lead([]) - 1), pt * lead(S_), len(set(S) & set(order[:K])), len(set(S) & set(S_))))
# resampling interval of the margin in points and leader stability
rng = np.random.default_rng(5); v = []; ok = 0
for _ in range(5000):
    J = rng.integers(0, N, N); lv = [np.isfinite(dB[k]).any() for k in range(m)]
    v.append(min(margin(d1[J], dB[k][J]) for k in range(m) if k != g))
v = np.array(v); print("resampling: 5%%, 50%%, 95%% quantiles of the margin %.2f %.2f %.2f points; margin zero in %d of 5000" % (*(pt * np.quantile(v, [.05, .5, .95])), (v <= 1e-12).sum()))
a = (d1 > 0).mean()
def bad(M):
    s = 0
    for k in range(m):
        if k != g: s += (1 - (np.sqrt(a) - np.sqrt((dB[k] <= 0).mean())) ** 2) ** M
    return s
print("panel size for 0.95 and 0.99:", next(M for M in range(1, 999) if bad(M) <= .05), next(M for M in range(1, 999) if bad(M) <= .01), " bound at N = 107: %.2e" % bad(107))
