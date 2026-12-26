"""Confirmations that are not exact, allowances in points, whole-expert version of the margin, toy example.
Partial confirmation: after a call the remaining error of expert s costs d/theta (theta = 0: exact confirmation).
The exchange argument is unchanged; the gain of a call is phi_s(mu; d) - phi_s(mu; d/theta)."""
import csv, itertools, numpy as np
from fast import *
from callback import *
pt = 50.0; inf = np.inf
def phi_(d1, d2, mu): return np.maximum(0, np.maximum(mu - d1, 2 * mu - np.where(np.isfinite(d2), d2, 1e300)))
def margin_theta(d1, d2, S, th):
    c = np.ones(len(d1)); c[list(S)] = 1 / th; return margin(d1 * c, d2 * c)
def best_theta(d1, d2, K, th):
    N = len(d1); a, b = d1 / th, d2 / th; f = np.isfinite(d2); best = (-1, None)
    cand = np.unique(np.r_[0, d1, d2[f] / 2, (d2 - d1)[f], a, b[f] / 2, (b - a)[f]])
    for mu in cand:
        p, q = phi_(d1, d2, mu), phi_(a, b, mu); g = p - q; S = np.argsort(-g, kind="stable")[:K]; v = mu - (p.sum() - g[S].sum()) / N
        if v > best[0] + 1e-15: best = (v, S[g[S] > 1e-12])
    return best
rng = np.random.default_rng(4); mx = 0; n_ = 0
for _ in range(400):
    N = int(rng.integers(3, 8)); d1 = np.where(rng.random(N) < .3, 0, rng.random(N)); d2 = np.where(rng.random(N) < .2, 0, d1 + rng.random(N)); d1 = np.where(d2 == 0, 0, d1)
    if rng.random() < .15: d2 = np.full(N, inf)
    if (levels(d1, d2)).sum() >= N: continue
    for th in (.5, .2):
        K = int(rng.integers(1, N)); v = best_theta(d1, d2, K, th)[0]; w = max(margin_theta(d1, d2, S, th) for S in itertools.combinations(range(N), K)); mx = max(mx, abs(v - w)); n_ += 1
print("partial confirmation, exact rule against enumeration: %d cases, largest difference %.1e" % (n_, mx))
C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
rows = list(csv.DictReader(open("weights_vanroekel2017.csv"))); xi = np.array([float(r["ksi"]) for r in rows]); order = np.argsort(-xi, kind="stable")
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]
S0 = set(best_callback(d1, d2, 10)[1].tolist())
for th in (.5, .25, .1):
    for K in (10, 20):
        v, S = best_theta(d1, d2, K, th); lead = min(margin_theta(d1, dB[k], S, th) for k in range(m) if k != g)
        print("theta %.2f K %d: margin %.2f points (leader over all rivals %.2f), least consistent %.2f, common with the exact-confirmation list of ten: %d" % (th, K, pt * v, pt * lead, pt * margin_theta(d1, d2, order[:K], th), len(S0 & set(S.tolist()))))
# whole experts: dynamic programme over total level
def whole(d1, d2):
    N = len(d1); lev = levels(d1, d2); D = np.full(2 * N + 1, inf); D[0] = 0
    for a, b in zip(d1, d2):
        E = D.copy(); E[1:] = np.minimum(E[1:], D[:-1] + a); E[2:] = np.minimum(E[2:], D[:-2] + b); D = E
    return D[N:].min() / N
print("margin if experts are moved whole: %.3f points; with split experts %.3f" % (pt * whole(d1, d2), pt * margin(d1, d2)))
print("levels: total %d, needed %d" % (levels(d1, d2).sum(), N))
# toy: six experts, two criteria (quality, price), option X best on quality, Y best on price
q = np.array([.51, .55, .62, .80, .30, .20]); W2 = np.c_[q, 1 - q]; A2 = np.eye(2); e1 = dist_L(A2, W2, 0); e2 = dist_B(A2, W2, 1)
for S in ([], [3], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3]): print("toy, confirmed", ["ABCDEF"[s] for s in S], "margin %.3f points" % (pt * margin(e1, e2, S)))
print("toy, best lists:", [["ABCDEF"[s] for s in best_callback(e1, e2, K)[1]] for K in (1, 2, 3, 4)], "interval margin", pt * separation_radius(e1, e2))
# aviation: who is asked first and about what
from run_aviation import W as WA, S as SC, NAMES
H = NAMES.index("HEFA"); L = NAMES.index("LH2")
for y in SC:
    AA = SC[y]; f1 = dist_L(AA, WA, H); f2 = dist_B(AA, WA, L); print(y, "levels", levels(f1, f2), "shift to LH2", (pt * f2).round(1), "irreversible after", [K for K in range(11) if np.isinf(best_callback(f1, f2, K)[0])][:1])
