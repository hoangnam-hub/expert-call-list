"""Margin after confirmations (sorting) against the linear program of Theorem 2, Step 1, solved with HiGHS; irreversibility rule."""
import numpy as np
from scipy.optimize import linprog
from callback import margin, levels, best_callback
rng = np.random.default_rng(7); mx = 0.0; n = inf_ = 0
for _ in range(3000):
    N = int(rng.integers(2, 12)); t = np.where(rng.random(N) < .35, 0, rng.random(N)); r = np.where(rng.random(N) < .25, 0, t + rng.random(N)); t = np.where(r == 0, 0, t)
    if rng.random() < .15: r = np.full(N, np.inf)
    lv = levels(t, r); C = rng.choice(N, int(rng.integers(0, N)), replace=False); free = np.setdiff1d(np.arange(N), C); M = len(free); f = np.isfinite(r[free])
    c = np.r_[t[free], np.where(f, np.where(f, r[free], 0), 0)] / N
    res = linprog(c, A_ub=np.vstack([-np.r_[np.ones(M), 2 * np.ones(M)][None], np.hstack([np.eye(M), np.eye(M)])]), b_ub=np.r_[-(N - lv[C].sum()), np.ones(M)], bounds=[(0, None)] * M + [(0, None if x else 0) for x in f], method="highs")
    v = margin(t, r, C)
    if res.status == 2: assert np.isinf(v); inf_ += 1
    else: assert res.status == 0; mx = max(mx, abs(v - res.fun)); n += 1
print("sorting against the linear program: %d feasible cases, largest difference %.1e; %d infeasible cases, all reported as infinite" % (n, mx, inf_))
ok = 0
for _ in range(500):
    N = int(rng.integers(3, 30)); n0 = int(rng.integers(N // 2 + 1, N + 1)); t = np.r_[rng.random(n0) + .01, np.zeros(N - n0)]; r = np.r_[t[:n0] + rng.random(n0), np.where(rng.random(N - n0) < .5, 0, rng.random(N - n0) + .01)]
    ok += min(K for K in range(1, N + 1) if np.isinf(best_callback(t, r, K)[0])) == N // 2 + 1
print("irreversible after exactly floor(N/2)+1 confirmations: %d of 500 panels with a majority leader" % ok)
