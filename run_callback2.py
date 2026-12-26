"""Fairer tests of the call-back rule.  (1) logistics panel when inconsistent experts are allowed larger errors;
(2) simple heuristics; (3) the call list with the question to ask; (4) random panels; (5) average case: call-backs that
correct errors, with the consistency check given perfect information on who errs most; (6) aviation panel."""
import csv, json
import numpy as np
from scipy.stats import spearmanr
from fast import *
from callback import *

C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
rows = list(csv.DictReader(open("weights_vanroekel2017.csv"))); xi = np.array([float(r["ksi"]) for r in rows]); resp = np.array([int(r["resp"]) for r in rows])
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]
def lead(d1_, dB_, S, i=g): return min(margin(d1_, dB_[k], S) for k in range(len(dB_)) if k != i)
order_xi = np.argsort(-xi, kind="stable")
print("inconsistency xi: min %.3f, quartiles %s, max %.3f" % (xi.min(), np.round(np.quantile(xi, [.25, .5, .75]), 3), xi.max()))
print("\n1. allowances kappa_s proportional to (xi_s + xi0), mean one")
print("xi0     K   no call   optimal   least consistent first   overlap   (rule that ignores xi, judged under the scaled model)")
for xi0 in (0.0, 0.01, 0.05, round(float(xi.mean()), 3)):
    kap = (xi + xi0) / (xi + xi0).mean(); kap = np.maximum(kap, 1e-9); e1 = d1 / kap; eB = [d / kap for d in dB]
    for K in (5, 10, 20):
        v, S, _ = best_callback(e1, eB[l], K); _, S0, _ = best_callback(d1, d2, K)
        print("%.3f  %3d   %.4f    %.4f    %.4f                   %d         %.4f" % (xi0, K, lead(e1, eB, []), lead(e1, eB, S), lead(e1, eB, order_xi[:K]), len(set(S) & set(order_xi[:K])), lead(e1, eB, S0)))

print("\n2. simple rules on the logistics panel (leader margin)")
lev = levels(d1, d2); near = np.argsort(np.where(lev == 0, d1, np.inf), kind="stable"); near2 = np.argsort(np.where(lev == 0, d2, np.inf), kind="stable")
print(" K  optimal  nearest to losing the leader  nearest to the rival")
for K in (5, 10, 20, 30): print("%2d  %.4f   %.4f                        %.4f" % (K, best_callback(d1, d2, K)[0], lead(d1, dB, near[:K]), lead(d1, dB, near2[:K])))
target = [min(K for K in range(0, 60) if best_callback(d1, d2, K)[0] >= t) for t in (0.03, 0.04, 0.05)]; print("fewest calls for a margin of 0.03, 0.04, 0.05:", target)

print("\n3. call list, K = 10 (weights in %, order of gain)"); v, S, mu = best_callback(d1, d2, 10); _, gain = terms(d1, d2, mu)
crit = ["C", "I", "S", "T", "TT", "IS"]; dd = A[g] - A[l]; print("Germany minus Luxembourg:", dict(zip(crit, dd.round(2))))
rank_xi = np.empty(N, int); rank_xi[order_xi] = np.arange(1, N + 1); lst = []
for s in sorted(S, key=lambda s: -gain[s]):
    # nearest point of the tie: move weight from the largest to the smallest difference
    w = W[s].copy(); need = w @ dd; j0 = dd.argmin(); mv = np.zeros(6)
    for j in np.argsort(-dd):
        if need <= 1e-12: break
        t = min(w[j], need / (dd[j] - dd[j0])); mv[j] -= t; mv[j0] += t; need -= t * (dd[j] - dd[j0])
    lst.append((int(resp[s]), W[s].round(4).tolist(), mv.round(4).tolist(), float(d1[s]), float(d2[s]), float(xi[s]), int(rank_xi[s])))
    print("expert %3d  w=%s  tipping shift %s  d1 %.4f d2 %.4f  xi %.3f (inconsistency rank %d)" % (lst[-1][0], (100 * W[s]).round(1), (100 * mv).round(1), d1[s], d2[s], xi[s], rank_xi[s]))
rx = rank_xi[S]; print("inconsistency ranks of the ten:", sorted(rx.tolist()), "median of the panel 54")

print("\n4. random panels: N = 50, m = 6, n = 4; ratio of the margin after K calls to the margin before (rival = most dangerous)")
rng = np.random.default_rng(83); R = {K: [] for K in (5, 10)}; cnt = 0
while cnt < 200:
    AA, WW = random_panel(rng, 6, 4, 50, alpha=float(rng.choice([0.5, 1.0, 3.0]))); b = shares(AA, WW); i = int(b.argmax())
    if (b == b[i]).sum() > 1: continue
    e1 = dist_L(AA, WW, i)
    if not np.isfinite(e1).all(): continue
    eB = [dist_B(AA, WW, k) for k in range(6)]; ms = [margin(e1, eB[k]) if k != i else np.inf for k in range(6)]; k = int(np.argmin(ms))
    if not np.isfinite(eB[k]).any() or ms[k] < 1e-6: continue
    cnt += 1; lv = levels(e1, eB[k]); nr = np.argsort(np.where(lv == 0, e1, np.inf), kind="stable")
    for K in R:
        v, S, _ = best_callback(e1, eB[k], K); rd = np.mean([margin(e1, eB[k], rng.choice(50, K, replace=False)) for _ in range(20)])
        R[K].append((v / ms[k], rd / ms[k], margin(e1, eB[k], nr[:K]) / ms[k], v / max(margin(e1, eB[k], nr[:K]), 1e-15)))
for K in R:
    a = np.array(R[K]); a = a[np.isfinite(a).all(1)]
    print("K = %2d (%d panels): optimal median %.2f [quartiles %.2f, %.2f]; random median %.2f; nearest-first median %.2f; nearest-first is optimal in %.0f%%, worst optimal/nearest %.2f"
          % (K, len(a), np.median(a[:, 0]), *np.quantile(a[:, 0], [.25, .75]), np.median(a[:, 1]), np.median(a[:, 2]), 100 * (a[:, 3] < 1 + 1e-9).mean(), a[:, 3].max()))
json.dump(dict(list10=lst), open("callback_list.json", "w"))
