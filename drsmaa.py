"""Distributionally robust rank acceptability analysis (DR-SMAA) -- reference implementation.

Notation follows the manuscript: A is the m x n score matrix (rows a_i), What the N x n matrix
of sampled weight vectors (rows in the unit simplex)."""
import numpy as np
from scipy.optimize import linprog, brentq

# ---------------------------------------------------------------- nominal analysis
def winners(A, What, tol=1e-12):
    V = What @ A.T
    best = V.max(1, keepdims=True)
    ties = (V >= best - tol).sum(1)
    return V.argmax(1), ties

def nominal_shares(A, What):
    w, ties = winners(A, What)
    assert (ties == 1).all(), "Assumption 1 (no ties at the sample points) is violated"
    return np.bincount(w, minlength=A.shape[0]) / len(What)

# ---------------------------------------------------------------- phi-divergence ball
def _F(phi, ph, p):
    return ph * phi(p / ph) + (1 - ph) * phi((1 - p) / (1 - ph))

PHI = {"chi2": lambda t: (t - 1.0) ** 2,
       "kl":   lambda t: (t * np.log(t) - t + 1.0) if t > 0 else 1.0,
       "tv":   lambda t: abs(t - 1.0)}

def phi_interval(ph, rho, phi="chi2"):
    """[l_rho(ph), u_rho(ph)] of Proposition 1 / Corollary 1."""
    if ph <= 0.0: return 0.0, 0.0
    if ph >= 1.0: return 1.0, 1.0
    if phi == "chi2":
        r = np.sqrt(rho * ph * (1 - ph)); return max(0.0, ph - r), min(1.0, ph + r)
    if phi == "tv":
        return max(0.0, ph - rho / 2), min(1.0, ph + rho / 2)
    f = PHI[phi]
    lo = 0.0 if _F(f, ph, 0.0) <= rho else brentq(lambda p: _F(f, ph, p) - rho, 0.0, ph)
    up = 1.0 if _F(f, ph, 1.0) <= rho else brentq(lambda p: _F(f, ph, p) - rho, ph, 1.0)
    return lo, up

# ---------------------------------------------------------------- Wasserstein ball (l1 norm)
def dist_l1(w0, G, h):
    """min ||w - w0||_1  s.t.  w in simplex, G w <= h.  Returns +inf if the set is empty."""
    n = len(w0)
    c = np.r_[np.zeros(n), np.ones(n)]
    A_ub = np.block([[np.eye(n), -np.eye(n)], [-np.eye(n), -np.eye(n)]]); b_ub = np.r_[w0, -w0]
    A_ub = np.vstack([A_ub, np.c_[G, np.zeros((G.shape[0], n))]]); b_ub = np.r_[b_ub, h]
    A_eq = np.r_[np.ones(n), np.zeros(n)][None, :]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=[(0, None)] * (2 * n), method="highs")
    return max(r.fun, 0.0) if r.status == 0 else np.inf

def dist_to_L(A, What, i, rivals=None):
    """delta^L_{is}: distance of each sample point to L_i = union_k {(a_i - a_k)'w <= 0}."""
    m = A.shape[0]; rivals = [k for k in range(m) if k != i] if rivals is None else rivals
    V = What @ A.T
    out = np.zeros(len(What))
    for s, w in enumerate(What):
        if any(V[s, i] <= V[s, k] + 1e-12 for k in rivals):       # already in L_i
            continue
        out[s] = min(dist_l1(w, (A[i] - A[k])[None, :], [0.0]) for k in rivals)
    return out

def dist_to_B(A, What, i, rivals=None):
    """delta^B_{is}: distance of each sample point to B_i = {(a_k - a_i)'w <= 0 for all k}."""
    m = A.shape[0]; rivals = [k for k in range(m) if k != i] if rivals is None else rivals
    G = np.array([A[k] - A[i] for k in rivals]); V = What @ A.T
    out = np.zeros(len(What))
    for s, w in enumerate(What):
        if all(V[s, i] >= V[s, k] - 1e-12 for k in rivals):
            continue
        out[s] = dist_l1(w, G, np.zeros(len(rivals)))
    return out

def V_C(delta, eps):
    """Worst-case probability of a closed set (Theorem 2) from the distances delta."""
    d = np.sort(np.asarray(delta, float)); N = len(d); B = N * eps; D = 0.0; K = 0
    while K < N and np.isfinite(d[K]) and D + d[K] <= B + 1e-13:
        D += d[K]; K += 1
    if K == N: return 1.0
    return (K + (B - D) / d[K]) / N if np.isfinite(d[K]) else K / N

def breakdown_radius(delta, tau):
    """eps*_i(tau) of Theorem 3 from the distances to L_i (requires 0 < tau <= nominal share)."""
    d = np.sort(np.asarray(delta, float)); N = len(d); th = N * (1 - tau)
    k = int(np.floor(th + 1e-12))
    return (d[:k].sum() + ((th - k) * d[k] if k < N else 0.0)) / N
