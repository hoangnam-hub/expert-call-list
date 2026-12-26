"""How good are simple nearest-first rules?  The 200 random panels of run_callback2.py and the logistics panel.
Rule T: supporters of the leader with the smallest tipping shifts.  Rule R: supporters of the leader with the smallest rival shifts.
Rule A: all experts who do not support the rival, smallest rival shift first."""
import json
import numpy as np
from fast import *
from callback import *
rng = np.random.default_rng(83); cnt = 0; Ks = (5, 10); out = {K: [] for K in Ks}
def rules(e1, e2):
    lv = levels(e1, e2); a = lambda x: np.argsort(x, kind="stable")
    return a(np.where(lv == 0, e1, np.inf)), a(np.where(lv == 0, e2, np.inf)), a(np.where(lv < 2, e2, np.inf))
while cnt < 200:
    AA, WW = random_panel(rng, 6, 4, 50, alpha=float(rng.choice([0.5, 1.0, 3.0]))); b = shares(AA, WW); i = int(b.argmax())
    if (b == b[i]).sum() > 1: continue
    e1 = dist_L(AA, WW, i)
    if not np.isfinite(e1).all(): continue
    eB = [dist_B(AA, WW, k) for k in range(6)]; ms = [margin(e1, eB[k]) if k != i else np.inf for k in range(6)]; k = int(np.argmin(ms))
    if not np.isfinite(eB[k]).any() or ms[k] < 1e-6: continue
    cnt += 1; r3 = rules(e1, eB[k])
    for K in Ks:
        rd = np.mean([margin(e1, eB[k], rng.choice(50, K, replace=False)) for _ in range(20)])
        out[K].append([best_callback(e1, eB[k], K)[0] / ms[k], rd / ms[k]] + [margin(e1, eB[k], r[:K]) / ms[k] for r in r3])
for K in Ks:
    a = np.array(out[K]); print("K = %d: best %.2f, random %.2f; medians of the rules T %.2f, R %.2f, A %.2f" % (K, *np.median(a, 0)))
    for j, nm in ((2, "T"), (3, "R"), (4, "A")):
        q = a[:, j] / a[:, 0]; print("   rule %s best in %.0f%% of the panels; share of the best margin: 5%% quantile %.2f, minimum %.3f; more than 10%% lost in %.0f%%" % (nm, 100 * (q > 1 - 1e-9).mean(), np.quantile(q, .05), q.min(), 100 * (q < .9).mean()))
C, A, W = load_lpi(); g, l = C.index("Germany"), C.index("Luxembourg"); d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(len(C))]; d2 = dB[l]
r3 = rules(d1, d2); print("logistics panel, margins in points")
for K in (5, 10, 20, 30, 40, 50): print("  K %2d best %.3f  T %.3f  R %.3f  A %.3f" % (K, 50 * best_callback(d1, d2, K)[0], *[50 * margin(d1, d2, r[:K]) for r in r3]), " same set as R:", set(best_callback(d1, d2, K)[1].tolist()) == set(r3[1][:K].tolist()))
R = np.random.default_rng(82); m0 = margin(d1, d2); rr = [margin(d1, d2, R.choice(107, 10, replace=False)) for _ in range(5000)]; print("random ten: mean +%.1f%%, 95%% quantile +%.1f%%, largest of 5000 +%.1f%%" % (100 * (np.mean(rr) / m0 - 1), 100 * (np.quantile(rr, .95) / m0 - 1), 100 * (max(rr) / m0 - 1)))
s = np.sort(50 * d2[d1 > 0]); print("rival shifts of the 71 supporters: ten smallest", s[:12].round(1), "median %.1f max %.1f" % (np.median(s), s.max()))
json.dump(dict(r=(50 * d2[d1 > 0]).tolist(), idx=np.where(d1 > 0)[0].tolist(), S=[int(x) for x in best_callback(d1, d2, 10)[1]]), open("figure1_shifts.json", "w"))
