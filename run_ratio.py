"""What if a call settles only a comparison and not the whole weight vector?  Logistics panel.
A call leaves a set F_s of weight vectors that agree with what the expert has confirmed, here a fixed ratio of the weights of some
criteria.  The shifts are recomputed over F_s; a call then replaces (t_s, r_s) by larger numbers (t'_s, r'_s), and the gain of the call
is phi_s(mu) - phi'_s(mu).  The exchange argument of Theorem 2 holds unchanged (supporting information, Section S2)."""
import itertools
import numpy as np
from scipy.optimize import linprog
from fast import *
from callback import *

def phi(d1, d2, mu): return np.maximum(0.0, np.maximum(mu - d1, 2 * mu - np.where(np.isfinite(d2), d2, 1e300)))
def value(d1, d2):
    """Margin from the shifts (infinite if the rival cannot draw level)."""
    seg = []
    for a, b in zip(d1, d2):
        if b <= 2 * a: seg.append((b / 2, 2.0)) if np.isfinite(b) else None
        else:
            if np.isfinite(a): seg.append((a, 1.0))
            if np.isfinite(b): seg.append((b - a, 1.0))
    need, cost = float(len(d1)), 0.0
    for u, q in sorted(seg):
        t = min(q, need); cost += t * u; need -= t
        if need <= 1e-12: return cost / len(d1)
    return np.inf
def best_partial(d1, d2, e1, e2, K):
    """Best K calls if a call replaces (d1, d2) by (e1, e2) >= (d1, d2); assumes that the optimum is finite."""
    N = len(d1); best = (-1.0, None); f = [x[np.isfinite(x)] for x in (d1, d2 / 2, d2 - d1, e1, e2 / 2, np.where(np.isfinite(e1) & np.isfinite(e2), e2, np.inf) - np.where(np.isfinite(e1), e1, 0))]
    for mu in np.unique(np.r_[0.0, np.concatenate(f)]):
        p, g = phi(d1, d2, mu), phi(d1, d2, mu) - phi(e1, e2, mu); S = np.argsort(-g, kind="stable")[:K]; v = mu - (p.sum() - g[S].sum()) / N
        if v > best[0] + 1e-15: best = (v, S)
    return best
def shift(w0, G, H):
    """Smallest l1-distance from w0 to {w in simplex: G w <= 0, H w = 0}."""
    n = len(w0); I = np.eye(n); Z = np.zeros((len(G), n)); A = np.vstack([np.hstack([I, -I]), np.hstack([-I, -I]), np.hstack([G, Z])])
    Ae = np.vstack([np.r_[np.ones(n), np.zeros(n)]] + [np.r_[h, np.zeros(n)] for h in H]); r = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=A, b_ub=np.r_[w0, -w0, np.zeros(len(G))], A_eq=Ae, b_eq=np.r_[1.0, np.zeros(len(H))], bounds=[(0, None)] * (2 * n), method="highs")
    return max(r.fun, 0.0) if r.status == 0 else np.inf

if __name__ == "__main__":
    # randomised check of the rule against enumeration
    rng = np.random.default_rng(95); worst = 0.0; n = 0
    for _ in range(300):
        N = int(rng.integers(4, 8)); lev = rng.integers(0, 3, N); d1 = np.where(lev == 0, rng.uniform(.01, .5, N), 0.0); d2 = np.where(lev == 2, 0.0, d1 + rng.uniform(0, .5, N)); e1 = d1 * rng.uniform(1, 4, N); e2 = np.maximum(d2 * rng.uniform(1, 4, N), e1)
        for K in (1, 2, 3):
            br = max(value(np.where(np.isin(np.arange(N), T), e1, d1), np.where(np.isin(np.arange(N), T), e2, d2)) for T in itertools.combinations(range(N), K)); worst = max(worst, abs(br - best_partial(d1, d2, e1, e2, K)[0])); n += 1
    print("rule against enumeration: %d cases, largest difference %.1e" % (n, worst))
    C, A, W = load_lpi(); N = len(W); crit = ["C", "I", "S", "T", "TT", "IS"]; d1 = dist_L(A, W, 0); d2 = dist_B(A, W, 1); lev = levels(d1, d2)
    full = best_callback(d1, d2, 10); print("margin now %.2f; ten full confirmations %.2f" % (50 * margin(d1, d2), 50 * full[0]))
    asks = {"S : IS": [("S", "IS")], "S : IS : T": [("S", "IS"), ("T", "IS")]}
    for nm, prs in asks.items():
        e1 = np.zeros(N); e2 = np.zeros(N)
        for s in range(N):
            H = []
            for a, b in prs: h = np.zeros(6); h[crit.index(a)] = W[s, crit.index(b)]; h[crit.index(b)] = -W[s, crit.index(a)]; H.append(h)
            if lev[s] == 0: e1[s] = min(shift(W[s], (A[0] - A[k])[None, :], H) for k in range(1, 10))
            if lev[s] < 2: e2[s] = shift(W[s], A - A[1], H)
        e1 = np.maximum(e1, d1); e2 = np.maximum(e2, d2)
        for K in (10, 20):
            S = best_callback(d1, d2, K)[1]; x1, x2 = d1.copy(), d2.copy(); x1[S] = e1[S]; x2[S] = e2[S]; v, Sb = best_partial(d1, d2, e1, e2, K); y1, y2 = d1.copy(), d2.copy(); y1[Sb] = e1[Sb]; y2[Sb] = e2[Sb]
            print("only %-10s confirmed, %d calls: list of the article %.2f, best list for this kind of call %.2f (check %.2f), common members %d" % (nm, K, 50 * value(x1, x2), 50 * v, 50 * value(y1, y2), len(set(S) & set(Sb))))
        S = full[1]; print("   shifts of the ten experts before", (50 * d2[S]).round(1), "after", (50 * e2[S]).round(1))
