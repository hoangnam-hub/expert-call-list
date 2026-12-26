"""Fast routines for the l1-Wasserstein analysis: closed-form distances to L_ik, batched LPs for B_k,
separation radius, reversal radius and random panels.  Notation as in the paper."""
import numpy as np
from scipy.optimize import linprog

TOL = 1e-12

def dist_L_pair(W, d):
    """l1-distance of every row of W to {w in simplex : d'w <= 0}, where d = a_i - a_k.
    Closed form: move weight from the criteria with the largest d_j to the criterion with the smallest d_j."""
    W = np.atleast_2d(W); g = W @ d; out = np.zeros(len(W)); pos = g > TOL
    if not pos.any(): return out
    dmin = d.min()
    if dmin > 0:                                   # i beats k for every weight vector
        out[pos] = np.inf; return out
    order = np.argsort(-d); gain = d[order] - dmin
    Wp = W[pos][:, order]; cum = np.cumsum(Wp * gain, 1); mass = np.cumsum(Wp, 1); need = g[pos]
    idx = np.minimum((cum < need[:, None]).sum(1), len(d) - 1); r = np.arange(len(need))
    prev = np.where(idx > 0, cum[r, np.maximum(idx - 1, 0)], 0.0)
    mprev = np.where(idx > 0, mass[r, np.maximum(idx - 1, 0)], 0.0)
    gi = gain[idx]; rest = np.where(gi > 0, (need - prev) / np.where(gi > 0, gi, 1.0), 0.0)
    out[pos] = 2.0 * (mprev + rest)
    return out

def dist_L(A, W, i):
    """delta^L_{is}: distance of each sample point to L_i = union_k L_ik."""
    return np.min([dist_L_pair(W, A[i] - A[k]) for k in range(len(A)) if k != i], 0)

class _LP:
    """min ||w - w0||_1 over the simplex subject to G w <= h, for many w0 with the same G, h."""
    def __init__(self, G, h):
        n = G.shape[1]; I = np.eye(n)
        self.A = np.vstack([np.hstack([I, -I]), np.hstack([-I, -I]), np.hstack([G, np.zeros_like(G)])])
        self.h = np.asarray(h, float); self.n = n
        self.c = np.r_[np.zeros(n), np.ones(n)]; self.Aeq = np.r_[np.ones(n), np.zeros(n)][None, :]
        self.fail = 0
    def __call__(self, w0, argmin=False):
        r = linprog(self.c, A_ub=self.A, b_ub=np.r_[w0, -w0, self.h], A_eq=self.Aeq, b_eq=[1.0],
                    bounds=[(0, None)] * (2 * self.n), method="highs")
        if r.status == 0: return (max(r.fun, 0.0), r.x[:self.n]) if argmin else max(r.fun, 0.0)
        if r.status != 2: self.fail += 1           # 2 = infeasible (empty region); anything else is a solver failure
        return (np.inf, None) if argmin else np.inf

def dist_B(A, W, k, count=None):
    """delta^B_{ks}: distance of each sample point to B_k = {k is a best alternative}."""
    G = np.array([A[j] - A[k] for j in range(len(A)) if j != k]); V = W @ A.T
    out = np.zeros(len(W)); lp = _LP(G, np.zeros(len(G))); empty = False
    for s in np.where(V[:, k] < V.max(1) - TOL)[0]:
        if empty: out[s] = np.inf; continue
        out[s] = lp(W[s]); empty = not np.isfinite(out[s])     # an empty region is empty for every sample point
    if count is not None: count["lp"] = count.get("lp", 0) + int((out > 0).sum()); count["fail"] = count.get("fail", 0) + lp.fail
    return out

def V_C(delta, eps):
    """Worst-case probability of a closed set from the distances (sorting formula)."""
    d = np.sort(np.asarray(delta, float)); N = len(d); B = N * eps; D = 0.0; K = 0
    while K < N and np.isfinite(d[K]) and D + d[K] <= B + 1e-13: D += d[K]; K += 1
    if K == N: return 1.0
    return (K + (B - D) / d[K]) / N if np.isfinite(d[K]) else K / N

def breakdown_radius(delta, tau):
    d = np.sort(np.asarray(delta, float)); N = len(d); th = N * (1 - tau); k = int(np.floor(th + 1e-12))
    return (d[:k].sum() + ((th - k) * d[k] if k < N else 0.0)) / N

def reversal_radius(d1, d2):
    """Exact reversal radius: greedy over the segments of each expert's convex cost envelope."""
    seg = []
    for a, b in zip(d1, d2):
        if b <= 2 * a: seg.append((b / 2, 2.0))
        else:
            seg.append((a, 1.0))
            if np.isfinite(b): seg.append((b - a, 1.0))
    need, cost = float(len(d1)), 0.0
    for u, q in sorted(seg):
        t = min(q, need); cost += t * u; need -= t
        if need <= 1e-12: return cost / len(d1)
    return np.inf

def reversal_lp(d1, d2):
    n = len(d1); fin = np.isfinite(d2)
    A = np.vstack([-np.r_[np.ones(n), 2 * np.ones(n)], np.hstack([np.eye(n), np.eye(n)])])
    r = linprog(np.r_[d1, np.where(fin, d2, 0.0)] / n, A_ub=A, b_ub=np.r_[-n, np.ones(n)],
                bounds=[(0, 1)] * n + [(0, 1) if f else (0, 0) for f in fin], method="highs")
    return r.fun

def separation_radius(d1, d2):
    """s = inf{e : V_L(e) + V_B(e) >= 1}; both terms are nondecreasing and continuous in e (bisection)."""
    f = lambda e: V_C(d1, e) + V_C(d2, e) - 1.0
    if f(0.0) >= 0: return 0.0
    lo, hi = 0.0, float(np.mean(d1)) + 1e-9          # at E = mean(d1) the first term equals one
    for _ in range(80):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi

def random_panel(rng, m, n, N, alpha=2.0):
    """Scores uniform on [0,1]; weights Dirichlet(alpha,...,alpha)."""
    return rng.random((m, n)), rng.dirichlet(alpha * np.ones(n), size=N)

def shares(A, W):
    return np.bincount((W @ A.T).argmax(1), minlength=len(A)) / len(W)

def load_lpi():
    """Logistics case study: country names, 10 x 6 score matrix (criteria C, I, S, T, TT, IS), 107 x 6 weights."""
    import csv
    C = ["Germany", "Luxembourg", "Sweden", "Netherlands", "Singapore", "Belgium", "Austria", "UK", "Hong Kong", "United States"]
    W = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open("weights_vanroekel2017.csv")))[1:]]); W /= W.sum(1, keepdims=True)
    sc = {r[0]: dict(zip(["C", "I", "IS", "S", "TT", "T"], map(float, r[3:]))) for r in list(csv.reader(open("lpi2016_top15.csv")))[1:]}
    A = np.array([[sc[c][k] for k in ["C", "I", "S", "T", "TT", "IS"]] for c in C])
    return C, A, W
