"""What if only a ranking of the criteria is known?  The 107 logistics experts are reduced to the rankings of their criteria (ties share
their ranks), weights are estimated from the rankings by two standard formulas, and the call list is computed from the estimates.  Its value
is then judged with the stated weights: how much does the safety margin grow if the experts on this list confirm?"""
import numpy as np
from scipy.stats import rankdata
from fast import *
from callback import *
C, A, W = load_lpi(); N, m = len(W), len(C); g = C.index("Germany"); pt = 50.0
R = np.array([rankdata(-w.round(6)) for w in W]); n = R.shape[1]
rs = n + 1 - R; rs = rs / rs.sum(1, keepdims=True)
c = np.array([sum(1 / k for k in range(j, n + 1)) / n for j in range(1, n + 1)]); roc = np.interp(R, np.arange(1, n + 1), c); roc = roc / roc.sum(1, keepdims=True)
t0 = dist_L(A, W, g); r0 = [dist_B(A, W, k) if k != g else None for k in range(m)]; lead = lambda S: min(margin(t0, r0[k], S) for k in range(m) if k != g); base = lead([]); l = C.index("Luxembourg")
rng = np.random.default_rng(6)
for nm, V in (("rank sum", rs), ("rank order centroid", roc)):
    b = shares(A, V); i = int(b.argmax()); t = dist_L(A, V, i); r = [dist_B(A, V, k) if k != i else None for k in range(m)]
    ms = [margin(t, r[k]) if k != i else np.inf for k in range(m)]; k = int(np.argmin(ms))
    print("%s: supporters %s; leader %s, most dangerous rival %s; %d of 107 experts have the same best country as with the stated weights; average error of the estimated weights %.1f points"
          % (nm, [(C[j], int(round(N * b[j]))) for j in np.argsort(-b)[:3]], C[i], C[k], ((V @ A.T).argmax(1) == (W @ A.T).argmax(1)).sum(), pt * np.abs(V - W).sum(1).mean()))
    for K in (5, 10, 20):
        S = best_callback(t, r[k], K)[1]; B = best_callback(t0, r0[l], K)[1]; rd = np.mean([lead(rng.choice(N, K, replace=False)) for _ in range(1000)])
        print("   %2d calls: list from rankings %+.0f%%, best list %+.0f%%, random %+.0f%%; common members %d" % (K, 100 * (lead(S) / base - 1), 100 * (lead(B) / base - 1), 100 * (rd / base - 1), len(set(S) & set(B))))
