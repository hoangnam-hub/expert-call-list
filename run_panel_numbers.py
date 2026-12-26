"""Every number of the article on the logistics and the aviation panel, in points of weight.
Distance between weight vectors: half the l1-distance = weight that must be shifted between criteria; 1 point = 0.01."""
import csv, numpy as np
from fast import *
from callback import *
pt = 50.0                                                   # l1-distance -> points
C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg"); b = shares(A, W)
rows = list(csv.DictReader(open("weights_vanroekel2017.csv"))); xi = np.array([float(r["ksi"]) for r in rows]); resp = np.array([int(r["resp"]) for r in rows])
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]; lev = levels(d1, d2); order = np.argsort(-xi, kind="stable")
print("mean weights:", W.mean(0).round(4), " average distance from the mean: %.1f points" % (pt * np.abs(W - W.mean(0)).sum(1).mean()))
S10 = best_callback(d1, d2, 10)[1]
print("\nrival          share   interval margin  safety margin  ratio  after ten calls")
for k in range(m):
    if k == g: continue
    s, R = separation_radius(d1, dB[k]), margin(d1, dB[k]); print("%-14s %.3f   %.2f             %.2f           %.2f   %.2f" % (C[k], b[k], pt * s, pt * R, R / s, pt * margin(d1, dB[k], S10)))
lead = lambda S: min(margin(d1, dB[k], S) for k in range(m) if k != g)
base = lead([]); print("\nmargin %.4f; least consistent ten: %.4f (%+.2f%%); rule: %.4f (%+.1f%%)" % (pt * base, pt * lead(order[:10]), 100 * (lead(order[:10]) / base - 1), pt * lead(S10), 100 * (lead(S10) / base - 1)))
print("fewest calls for 1.5, 2, 2.5, 3 points:", [min(K for K in range(0, 60) if pt * best_callback(d1, d2, K)[0] >= t) for t in (1.5, 2, 2.5, 3)], " irreversible with", min(K for K in range(0, 108) if np.isinf(best_callback(d1, d2, K)[0])))
rk = np.empty(N, int); rk[order] = np.arange(1, N + 1); mu = best_callback(d1, d2, 10)[2]; gain = terms(d1, d2, mu)[1]
print("\ncall list (weights in %; shift from service quality to international shipments at which Luxembourg draws level)")
for s in sorted(S10, key=lambda s: -gain[s]): print("expert %3d  S %4.1f  IS %4.1f   first shift %.1f  to the rival %.1f  gain %.2f  xi %.3f rank %d" % (resp[s], 100 * W[s, 2], 100 * W[s, 5], pt * d1[s], pt * d2[s], pt * gain[s] / N, xi[s], rk[s]))
sup = lev == 0; print("shifts of Germany's supporters: min %.1f median %.1f max %.1f points; of Luxembourg's supporters to losing them: " % tuple(pt * np.quantile(d1[sup], [0, .5, 1])), (pt * np.sort(dist_L(A, W, l)[lev == 2])[:5]).round(2), "median %.1f" % (pt * np.median(dist_L(A, W, l)[lev == 2])))
# does the published index (equal weights) agree, and the thresholds of the mean weights
print("overall value with the mean weights:", dict(zip(C, (A @ W.mean(0)).round(3))))
# only the first trade-off?  share of Germany's supporters whose nearest tie with Luxembourg uses only S -> IS
dd = A[g] - A[l]; one = [(W[s] @ dd) <= W[s, 2] * (dd[2] - dd.min()) + 1e-12 for s in np.where(sup)[0]]; print("supporters of Germany who tip by shifting weight from S to IS alone: %d of %d" % (sum(one), sup.sum()))

# aviation panel
from run_aviation import W as WA, S as SC, NAMES
print("\naviation panel (10 stakeholders)"); H = NAMES.index("HEFA")
for y, AA in SC.items():
    e1 = dist_L(AA, WA, H); eB = [dist_B(AA, WA, k) for k in range(3)]; bb = shares(AA, WA)
    f = lambda T: min(margin(e1, eB[k], T) for k in range(3) if k != H); k = min((q for q in range(3) if q != H), key=lambda q: margin(e1, eB[q]))
    print(y, "shares", dict(zip(NAMES, bb.round(2))), "margin %.3f points, rival %s; interval margin %.3f;" % (pt * f([]), NAMES[k], pt * separation_radius(e1, eB[k])),
          "after 1, 2, 3 calls:", [(round(pt * f(best_callback(e1, eB[k], K)[1]), 2), (best_callback(e1, eB[k], K)[1] + 1).tolist()) for K in (1, 2, 3)], "tipping shifts", (pt * e1).round(1))
