"""Whom to call back.  If an expert confirms the stated weights, the adversary can no longer move this expert.
For a budget of K call-backs, best_callback() returns the set of experts whose confirmation raises the safety margin of
the leader against a rival the most, and the new margin.  Exact: exchange of two maximisations in the one-variable
(Lagrangian) form of the margin, evaluated at the finitely many breakpoints of the experts' terms."""
import numpy as np
from fast import reversal_radius

def levels(d1, d2):
    """2: the rival is (or ties for) first, 1: neither leads, 0: the leader is the unique winner."""
    return np.where(d2 <= 0, 2, np.where(d1 <= 0, 1, 0))

def terms(d1, d2, mu):
    """phi_s(mu) = max(0, mu - d1, 2 mu - d2) and the gain of a confirmation, phi_s(mu) - level * mu."""
    d2f = np.where(np.isfinite(d2), d2, 1e300)
    phi = np.maximum(0.0, np.maximum(mu - d1, 2 * mu - d2f))
    return phi, phi - levels(d1, d2) * mu

def margin(d1, d2, confirmed=()):
    """Safety margin when the experts in `confirmed` cannot be moved (inf if no change of the others lets the rival draw level)."""
    N = len(d1); lev = levels(d1, d2); c = np.zeros(N, bool); c[list(confirmed)] = True
    seg = []; need = float(N - lev[c].sum())
    for a, b in zip(d1[~c], d2[~c]):
        if b <= 2 * a: seg.append((b / 2, 2.0))
        else:
            seg.append((a, 1.0))
            if np.isfinite(b): seg.append((b - a, 1.0))
    cost = 0.0
    if need <= 1e-12: return 0.0
    for u, q in sorted(seg):
        t = min(q, need); cost += t * u; need -= t
        if need <= 1e-12: return cost / N
    return np.inf

def best_callback(d1, d2, K):
    """max over sets S of at most K experts of margin(d1, d2, S); returns (value, S, mu)."""
    N = len(d1); lev = levels(d1, d2); mx = np.where(np.isfinite(d2), 2, 1)
    if N - mx.sum() + np.sort(mx - lev)[::-1][:K].sum() > 1e-9:          # K confirmations make the lead irreversible
        S = np.argsort(-(mx - lev), kind="stable")[:K]; return np.inf, S, np.inf
    f = np.isfinite(d2); cand = np.unique(np.r_[0.0, d1, d2[f] / 2, d2[f] - d1[f]]); best = (-1.0, None, None)
    for mu in cand:
        phi, g = terms(d1, d2, mu); S = np.argsort(-g, kind="stable")[:K]
        v = mu - (phi.sum() - g[S].sum()) / N
        if v > best[0] + 1e-15: best = (v, S[g[S] > 1e-12], mu)
    return best
