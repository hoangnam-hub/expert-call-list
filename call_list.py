"""Safety margin of a panel's verdict and the list of experts to ask again.

Usage:   python call_list.py weights.csv scores.csv 10
  weights.csv   one row per expert: name of the expert, then one column per criterion (weights; each row is rescaled to sum 1)
  scores.csv    one row per alternative: name, then the same criteria (larger scores are better)
  10            number of experts that can be asked again (default 5)
Example: python call_list.py example_weights.csv example_scores.csv 10
Needs numpy, scipy and the files fast.py, callback.py and verdict.py in the same folder.  All results are in points of weight (1 point = 1% of
the total weight)."""
import csv, sys
import numpy as np
from fast import dist_L, dist_B, shares
from callback import margin, best_callback, terms, levels
from verdict import best_verdict, whole_margin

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
    N, m = len(W), len(A); b = shares(A, W); i = int(b.argmax()); t = dist_L(A, W, i); r = {k: dist_B(A, W, k) for k in range(m) if k != i}
    print("Verdict: %s is best for %d of %d experts." % (alts[i], round(b[i] * N), N))
    if (b == b.max()).sum() > 1: print("The first place is tied; no margin exists."); return
    if np.isinf(t).all(): print("%s is best for every weight vector; the weights do not matter." % alts[i]); return
    R = {k: margin(t, r[k]) for k in r}; k = min(R, key=R.get)
    print("\n%-22s supporters  safety margin of %s" % ("Rival", alts[i]))
    for j in sorted(R, key=R.get): print("%-22s %6d      %.2f points per expert" % (alts[j], round(b[j] * N), 50 * R[j]))
    print("\nThe verdict is certain as long as the average error is below %.2f points.  Most dangerous rival: %s." % (50 * R[k], alts[k]))
    wm = min(whole_margin(t, r[j]) for j in r)
    if wm > R[k] + 1e-9: print("If every expert has one true weight vector, this limit is %.2f points." % (50 * wm))
    q = best_verdict(t, r, K); S = [int(s) for s in q["S"]]; v2 = q["value"]; txt = "without limit" if np.isinf(v2) else "to %.2f points" % (50 * v2)
    after = {j: margin(t, r[j], S) for j in r}; mu = best_callback(t, r[k], K)[2]; g = terms(t, r[k], mu if np.isfinite(mu) else 1e6)[1]; S = sorted(S, key=lambda s: -g[s])
    print("\nAsk these %d experts again to confirm their complete weights.  If all confirm, the margin grows %s." % (len(S), txt))
    if q["solved"] and q["value"] > q["start"] + 1e-9: print("The list against %s alone would reach only %.2f points, because another rival is then closer.  This list was found by the integer program and is best against all rivals together." % (alts[k], 50 * q["start"]))
    elif q["solved"]: print("The check was inconclusive; the integer program confirms that no list is better against all rivals together.")
    else: print("Check passed: the list is best against all rivals together.")
    for s in S:
        riv = min((j for j in r if r[j][s] > 0), key=lambda j: r[j][s], default=k) if q["solved"] else k; D = A[i] - A[riv]
        if W[s] @ D <= 0: print("  %-14s supports another alternative; %.1f points from %s" % (experts[s], 50 * r[riv][s], alts[riv])); continue
        frm, to = tradeoff(W[s], D); print("  %-14s compare %s with %s  (%s; %s would be level after a shift of %.1f points)" % (experts[s], " and ".join("%s (%.1f%%)" % (crit[j], 100 * W[s, j]) for j, _ in frm), "%s (%.1f%%)" % (crit[to], 100 * W[s, to]), "stated weights in brackets", alts[riv], sum(p for _, p in frm)))
    return R, S

if __name__ == "__main__":
    c1, experts, W = read(sys.argv[1]); c2, alts, A = read(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    if sorted(c1) != sorted(c2): sys.exit("The two files must have the same criteria in their header rows.")
    A = A[:, [c2.index(c) for c in c1]]
    if (W < 0).any() or (W.sum(1) <= 0).any(): sys.exit("Weights must be nonnegative and not all zero.")
    analyse(c1, experts, W / W.sum(1, keepdims=True), alts, A, K)
