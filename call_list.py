"""Safety margin of a panel's verdict and the list of experts to ask again.

Usage:   python call_list.py weights.csv scores.csv 10
  weights.csv   one row per expert: name of the expert, then one column per criterion (weights; each row is rescaled to sum 1)
  scores.csv    one row per alternative: name, then the same criteria (larger scores are better)
  10            number of experts that can be asked again (default 5)
Example: python call_list.py example_weights.csv example_scores.csv 10
Needs numpy, scipy and the files fast.py and callback.py in the same folder.  All results are in points of weight (1 point = 1% of
the total weight)."""
import csv, sys
import numpy as np
from fast import dist_L, dist_B, shares
from callback import margin, best_callback, terms, levels

def read(path):
    r = list(csv.reader(open(path, newline="", encoding="utf-8-sig"))); return r[0][1:], [x[0] for x in r[1:] if x], np.array([[float(v) for v in x[1:]] for x in r[1:] if x])

def tradeoff(w, D):
    """Smallest shift of weight that removes the lead D'w > 0: list of (criterion, points taken) and the criterion that receives them."""
    need = float(w @ D); j0 = int(D.argmin()); out = []
    for j in np.argsort(-D, kind="stable"):
        if need <= 1e-12 or D[j] <= D[j0]: break
        t = min(w[j], need / (D[j] - D[j0])); need -= t * (D[j] - D[j0])
        if t > 1e-12: out.append((int(j), 100 * t))
    return out, j0

def analyse(crit, experts, W, alts, A, K):
    N, m = len(W), len(A); b = shares(A, W); i = int(b.argmax()); t = dist_L(A, W, i); r = [dist_B(A, W, k) if k != i else None for k in range(m)]
    print("Verdict: %s is best for %d of %d experts." % (alts[i], round(b[i] * N), N))
    if (b == b.max()).sum() > 1: print("The first place is tied; no margin exists."); return
    if np.isinf(t).all(): print("%s is best for every weight vector; the weights do not matter." % alts[i]); return
    R = np.array([margin(t, r[k]) if k != i else np.inf for k in range(m)]); k = int(R.argmin())
    print("\n%-22s supporters  safety margin of %s" % ("Rival", alts[i]))
    for j in np.argsort(R, kind="stable"):
        if j != i: print("%-22s %6d      %.2f points per expert" % (alts[j], round(b[j] * N), 50 * R[j]))
    print("\nThe verdict is certain as long as the average error is below %.2f points.  Most dangerous rival: %s." % (50 * R[k], alts[k]))
    v, S, mu = best_callback(t, r[k], K); after = np.array([margin(t, r[j], S) if j != i else np.inf for j in range(m)])
    if np.isinf(mu): mu = 1e6
    g = terms(t, r[k], mu)[1]; S = sorted(S, key=lambda s: -g[s]); v2 = after.min()
    print("\nAsk these %d experts again.  If all confirm, the margin grows %s." % (len(S), "without limit" if np.isinf(v2) else "to %.2f points" % (50 * v2)))
    if int(after.argmin()) != k and np.isfinite(v2): print("Note: after the calls %s is the most dangerous rival; also run the list against it." % alts[int(after.argmin())])
    D = A[i] - A[k]
    for s in S:
        if W[s] @ D <= 0: print("  %-14s supports a third alternative; %.1f points from %s" % (experts[s], 50 * r[k][s], alts[k])); continue
        frm, to = tradeoff(W[s], D); print("  %-14s compare %s with %s  (%s; %s would be level after a shift of %.1f points)" % (experts[s], " and ".join("%s (%.1f%%)" % (crit[j], 100 * W[s, j]) for j, _ in frm), "%s (%.1f%%)" % (crit[to], 100 * W[s, to]), "stated weights in brackets", alts[k], sum(p for _, p in frm)))
    return R, S

if __name__ == "__main__":
    c1, experts, W = read(sys.argv[1]); c2, alts, A = read(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    if sorted(c1) != sorted(c2): sys.exit("The two files must have the same criteria in their header rows.")
    A = A[:, [c2.index(c) for c in c1]]
    if (W < 0).any() or (W.sum(1) <= 0).any(): sys.exit("Weights must be nonnegative and not all zero.")
    analyse(c1, experts, W / W.sum(1, keepdims=True), alts, A, K)
