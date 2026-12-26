"""Checks of single statements in the text of the article."""
import csv, numpy as np
from math import comb
from scipy.stats import spearmanr
from fast import *
from callback import *
pt = 50.0; C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
rows = list(csv.DictReader(open("weights_vanroekel2017.csv"))); xi = np.array([float(r["ksi"]) for r in rows]); resp = [int(r["resp"]) for r in rows]
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]; lead = lambda S: min(margin(d1, dB[k], S) for k in range(m) if k != g)
print("number of lists of ten: %.2e" % comb(107, 10)); print("only expert 36 confirms: %.4f (before %.4f)" % (pt * lead([resp.index(36)]), pt * lead([])))
order = np.argsort(-xi, kind="stable"); print("each of the ten least consistent alone:", [round(pt * lead([s]), 4) for s in order[:10]])
print("K < 54, Luxembourg stays the most dangerous rival:", all(np.argmin([margin(d1, dB[k], S) if k != g else np.inf for k in range(m)]) == l for S in (best_callback(d1, d2, K)[1] for K in range(0, 54))))
sup = d1 > 0; print("rank correlation inconsistency / tipping shift among supporters: %.3f" % spearmanr(xi[sup], d1[sup]).statistic); print("dist from mean %.1f" % (pt * np.abs(W - W.mean(0)).sum(1).mean()))
print("allowance ratio at xi0 = 0.01: %.1f" % ((xi.max() + .01) / (xi.min() + .01))); print("Sweden minus Germany", (A[C.index("Sweden")] - A[g]).round(2), " Luxembourg minus Germany", (A[l] - A[g]).round(2))
k3 = [s for s in best_callback(d1 / ((xi + .01) / (xi + .01).mean()), d2 / ((xi + .01) / (xi + .01).mean()), 10)[1] if s in order[:10]]; print("inconsistent experts on the weighted list:", [(resp[s], round(pt * d1[s], 1), round(pt * d2[s], 1)) for s in k3])
E1 = np.eye(3); w = np.array([[.55, 0, .45], [0, .45, .55]]); a, b = dist_L(E1, w, 0), dist_B(E1, w, 1); print("sharp example: shifts", pt * a, pt * b, "margin %.3f interval margin %.3f" % (pt * margin(a, b), pt * separation_radius(a, b)))
with open("example_weights.csv", "w", newline="") as f:
    u = csv.writer(f); u.writerow(["expert", "C", "I", "S", "T", "TT", "IS"]); [u.writerow([r] + [repr(float(x)) for x in w_]) for r, w_ in zip(resp, W)]
with open("example_scores.csv", "w", newline="") as f:
    u = csv.writer(f); u.writerow(["country", "C", "I", "S", "T", "TT", "IS"]); [u.writerow([c] + [repr(float(x)) for x in a_]) for c, a_ in zip(C, A)]
