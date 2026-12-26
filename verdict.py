"""The verdict as a whole: call lists that count for all rivals at once.
Theorem 2 gives the best list against one rival.  best_verdict() maximises the smallest margin over all rivals:
  1. upper bound U = smallest, over the rivals, of the best margin that K calls can reach against that rival alone;
  2. if the list against the most dangerous rival attains U, or if this rival is still a most dangerous one after the calls,
     the list is optimal for the verdict as a whole (Theorem 2(d) and Proposition 1(a));
  3. otherwise a swap search improves the list, and the mixed-integer program of Proposition 1(b) finds the exact optimum.  Rivals
     whose margin is at least U without any call, and prices that cannot beat the best list known so far, are left out.
U can be infinite (every rival can be excluded for good, but perhaps not all of them by the same list).  The program then uses a finite
cap H that is larger than every finite shift and hence larger than every finite margin; the value H means that the verdict is irreversible.
whole_margin() is the margin when every expert keeps a single weight vector, so that nobody is split between two positions."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from callback import margin, best_callback, terms, levels

TOL = 1e-11

def lead(d1, dB, S):
    """Smallest margin over the rivals after the experts in S have confirmed.  dB: dictionary rival -> rival shifts."""
    return min(margin(d1, d2, S) for d2 in dB.values())

def whole_margin(d1, d2, confirmed=()):
    """Smallest average shift if every expert is moved to one new weight vector (recursion over the total level)."""
    N = len(d1); lev = levels(d1, d2); c = np.zeros(N, bool); c[list(confirmed)] = True; best = np.full(N + 1, np.inf); best[0] = 0.0
    for s in range(N):
        opts = [(int(lev[s]), 0.0)] if c[s] else [(0, 0.0), (1, d1[s]), (2, d2[s])]; new = np.full(N + 1, np.inf)
        for l, cost in opts:
            if np.isfinite(cost): np.minimum.at(new, np.minimum(np.arange(N + 1) + l, N), best + cost)
        best = new
    return best[N] / N

def swap_search(d1, dB, K, S):
    """Fill the list S up to K experts and exchange single experts as long as the smallest margin grows."""
    S = [int(s) for s in S]; rest = [s for s in range(len(d1)) if s not in S]
    while len(S) < K and rest: S.append(max(rest, key=lambda s: lead(d1, dB, S + [s]))); rest.remove(S[-1])
    val = lead(d1, dB, S); go = np.isfinite(val)
    while go:
        go = False; best = (val + 1e-12, None)
        for a in range(len(S)):
            for q in rest:
                v = lead(d1, dB, S[:a] + S[a + 1:] + [q])
                if v > best[0]: best = (v, (a, q))
        if best[1]: a, q = best[1]; rest.remove(q); rest.append(S[a]); S[a] = q; val = best[0]; go = np.isfinite(val)
    return np.array(S, int), val

def _program(d1, dB, K, act, one, cap, LB):
    """Proposition 1(b).  Variables: x (experts), y (one price per rival), v (expert s counted at price mu), z."""
    N = len(d1); rows = []
    for q, j in enumerate(act):
        d2 = dB[j]; f = np.isfinite(d2); M = np.unique(np.r_[0.0, d1, d2[f] / 2, d2[f] - d1[f]])
        if np.isinf(one[j][0]): M = np.r_[M, M.max() + N * cap]                # a price beyond the last breakpoint
        for mu in M:
            phi, g = terms(d1, d2, mu); b = mu - phi.sum() / N
            if b + np.sort(g)[::-1][:K].sum() / N >= LB - TOL: rows.append((q, b, g / N))
    ny = len(rows); pairs = [(m, s) for m in range(ny) for s in range(N) if rows[m][2][s] > 1e-13]; iv = {p: N + ny + a for a, p in enumerate(pairs)}
    n = N + ny + len(pairs) + 1; sc = 1.0 / cap; r, c, w, lo, hi = [], [], [], [], []
    def row(ent, l, h):
        for a, b in ent: r.append(len(lo)); c.append(a); w.append(b)
        lo.append(l); hi.append(h)
    for q in range(len(act)):
        mine = [m for m in range(ny) if rows[m][0] == q]
        row([(n - 1, 1.0)] + [(N + m, -rows[m][1] * sc) for m in mine] + [(iv[m, s], -rows[m][2][s] * sc) for m in mine for s in range(N) if (m, s) in iv], -np.inf, 0.0)
        row([(N + m, 1.0) for m in mine], 1.0, 1.0)
        for s in range(N):
            e = [(iv[m, s], 1.0) for m in mine if (m, s) in iv]
            if e: row(e + [(s, -1.0)], -np.inf, 0.0)
    for (m, s), a in iv.items(): row([(a, 1.0), (N + m, -1.0)], -np.inf, 0.0)
    for m in range(ny):                                                        # implied by the others; makes the relaxation tighter
        e = [(iv[m, s], 1.0) for s in range(N) if (m, s) in iv]
        if e: row(e + [(N + m, -float(K))], -np.inf, 0.0)
    row([(s, 1.0) for s in range(N)], -np.inf, float(K))
    A = coo_matrix((w, (r, c)), shape=(len(lo), n)).tocsr(); cost = np.zeros(n); cost[-1] = -1.0; lb = np.zeros(n); lb[-1] = LB * sc * (1 - 1e-9)
    q = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=np.r_[np.ones(N + ny), np.zeros(n - N - ny)], bounds=Bounds(lb, np.ones(n)), options=dict(mip_rel_gap=1e-9))
    if q.x is None: raise RuntimeError("integer program: " + q.message)
    return np.where(q.x[:N] > 0.5)[0], -q.fun / sc, (ny, len(pairs), len(act))

def best_verdict(d1, dB, K, always_solve=False):
    """Returns a dictionary: S (best list), value, upper (the bound U), start (value of the list against the most dangerous
    rival), check (True if that list is certified), solved (True if the integer program was needed), bound (proved by the program)."""
    one = {j: best_callback(d1, d2, K) for j, d2 in dB.items()}; base = {j: margin(d1, d2) for j, d2 in dB.items()}
    U = min(v for v, _, _ in one.values()); k0 = min(base, key=base.get); S0 = np.asarray(one[k0][1], int); start = lead(d1, dB, S0)
    ok = start >= U - TOL if np.isfinite(U) else np.isinf(start)
    ok = ok or margin(d1, dB[k0], S0) <= start + TOL
    res = dict(S=S0, value=start, upper=U, start=start, check=bool(ok), solved=False, rival=k0, search=start)
    if ok and not always_solve: return res
    S, v = swap_search(d1, dB, K, S0); res["search"] = v
    if v > res["value"]: res["S"], res["value"] = S, v
    if np.isinf(res["value"]): return res
    H = 1.0 + max(max(d1[np.isfinite(d1)].max(), d2[np.isfinite(d2)].max() if np.isfinite(d2).any() else 0.0) for d2 in dB.values()); cap = min(U, H)
    act = [j for j in dB if base[j] < cap - TOL]
    if not act: return res
    S, bd, size = _program(d1, dB, K, act, one, cap, res["value"]); v = lead(d1, dB, S); res.update(solved=True, bound=bd, size=size)
    if v > res["value"]: res["S"], res["value"] = S, v
    return res
