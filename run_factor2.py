"""Check of the bound  s <= R <= min(2s, E)  between the separation radius s, the reversal radius R and the
extinction radius E, and of the example in which R = 2s."""
import sys, time, json
import numpy as np
from fast import *
from drsmaa import dist_l1

# 1. closed-form distance to L_ik against the linear program
rng = np.random.default_rng(11); err = 0.0
for _ in range(400):
    n = int(rng.integers(2, 8)); d = rng.normal(size=n); w = rng.dirichlet(np.ones(n))
    err = max(err, abs(dist_L_pair(w, d)[0] - dist_l1(w, d[None, :], [0.0])) if d.min() <= 0 or w @ d <= 0 else 0.0)
print("closed-form distance to L_ik vs LP, max abs error on 400 cases: %.1e" % err)

# 2. the sharp example: three alternatives with unit score vectors, two experts
A = np.eye(3); W = np.array([[0.55, 0.0, 0.45], [0.0, 0.45, 0.55]])
d1 = dist_L(A, W, 0); d2 = dist_B(A, W, 1)
print("example: d =", d1.round(4), "f =", d2.round(4), "| s = %.4f, R = %.4f, E = %.4f" % (separation_radius(d1, d2), reversal_radius(d1, d2), d1.mean()))
W3 = np.vstack([W[:1], W]); d1 = dist_L(A, W3, 0); d2 = dist_B(A, W3, 1)        # a second expert with the first weight vector: alternative 1 leads alone
print("example with three experts: shares", shares(A, W3).round(3), "| s = %.4f, R = %.4f, E = %.4f" % (separation_radius(d1, d2), reversal_radius(d1, d2), d1.mean()))

# 3. random panels
P = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(12); rows = []; t0 = time.time(); cnt = {}
for p in range(P):
    m = int(rng.integers(3, 6)); n = int(rng.integers(2, 5)); N = int(rng.integers(4, 21))
    A, W = random_panel(rng, m, n, N, alpha=float(rng.choice([0.5, 1.0, 3.0])))
    b = shares(A, W); i = int(b.argmax()); d1 = dist_L(A, W, i)
    if not np.isfinite(d1).all(): continue                   # L_i empty: the leader wins for every weight vector
    for k in range(m):
        if k == i or b[k] >= b[i]: continue
        d2 = dist_B(A, W, k, cnt); s = separation_radius(d1, d2); R = reversal_radius(d1, d2); E = d1.mean()
        rows.append((s, R, E, abs(R - reversal_lp(d1, d2)), np.isfinite(d2).any()))
r = np.array(rows, float); s, R, E = r[:, 0], r[:, 1], r[:, 2]
print("%d panels, %d leader-rival pairs, %d linear programs, %d solver failures, %.0f s" % (P, len(r), cnt["lp"], cnt["fail"], time.time() - t0))
print("largest violation of s <= R: %.1e;  of R <= 2s: %.1e;  of R <= E: %.1e;  sorting rule vs LP: %.1e"
      % (max(0, (s - R).max()), max(0, (R - 2 * s).max()), max(0, (R - E).max()), r[:, 3].max()))
ok = s > 1e-9; q = R[ok] / s[ok]
print("R/s over %d pairs with s > 0: min %.4f, median %.4f, 90%% quantile %.4f, max %.4f; share with R = s: %.3f; share with R/s > 1.9: %.3f"
      % (ok.sum(), q.min(), np.median(q), np.quantile(q, .9), q.max(), (q < 1 + 1e-9).mean(), (q > 1.9).mean()))
print("pairs in which the rival can never be first (B_k empty): %d; there R = E in all: %s" % ((r[:, 4] == 0).sum(), bool(np.allclose(R[r[:, 4] == 0], E[r[:, 4] == 0]))))
json.dump({"s": s.tolist(), "R": R.tolist(), "E": E.tolist()}, open("factor2_results.json", "w"))
