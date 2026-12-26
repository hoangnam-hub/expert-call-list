"""Call-back theorem: exactness against enumeration, and the logistics panel (whom to call back, and what it buys)."""
import csv, itertools, json
import numpy as np
from fast import *
from callback import *

rng = np.random.default_rng(81); worst = 0.0; n = 0; nested = 0; ntot = 0
for _ in range(400):
    m = int(rng.integers(3, 6)); nc = int(rng.integers(2, 5)); N = int(rng.integers(4, 11))
    A, W = random_panel(rng, m, nc, N, alpha=float(rng.choice([0.5, 1.0, 3.0]))); b = shares(A, W); i = int(b.argmax()); d1 = dist_L(A, W, i)
    if not np.isfinite(d1).all(): continue
    for k in range(m):
        if k == i or b[k] >= b[i]: continue
        d2 = dist_B(A, W, k)
        assert abs(margin(d1, d2) - reversal_radius(d1, d2)) < 1e-12
        prev = None
        for K in range(1, min(N, 5)):
            v, S, mu = best_callback(d1, d2, K); br = max(margin(d1, d2, T) for T in itertools.combinations(range(N), K))
            if np.isinf(v) or np.isinf(br): assert np.isinf(v) and np.isinf(br), (v, br)
            else:
                worst = max(worst, abs(v - br), abs(margin(d1, d2, S) - br)); n += 1
                if prev is not None: ntot += 1; nested += set(prev) <= set(S)
                prev = S
print("exact rule against enumeration of all sets: %d cases, largest difference %.1e; optimal sets nested in %d of %d steps" % (n, worst, nested, ntot))

C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
xi = np.array([float(r["ksi"]) for r in csv.DictReader(open("weights_vanroekel2017.csv"))]); resp = [r["resp"] for r in csv.DictReader(open("weights_vanroekel2017.csv"))]
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]; lev = levels(d1, d2)
lead = lambda S: min(margin(d1, dB[k], S) for k in range(m) if k != g)
print("\nmargin without call-backs %.4f; levels: %s" % (lead([]), np.bincount(lev)))
order_xi = np.argsort(-xi, kind="stable"); R = np.random.default_rng(82)
print(" K   optimal  leader margin  |  least consistent first  |  random (mean, 95%)   | members of the optimal set that are among the K least consistent")
res = []
for K in (0, 1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 53, 54):
    v, S, mu = best_callback(d1, d2, K); ra = np.array([lead(R.choice(N, K, replace=False)) for _ in range(400)]) if K else np.array([lead([])])
    res.append((K, float(v), float(lead(S)), float(lead(order_xi[:K])), float(ra.mean()), float(np.quantile(ra, .95))))
    print("%3d  %.4f   %.4f         |  %.4f                 |  %.4f  %.4f       | %d" % (*res[-1], len(set(S) & set(order_xi[:K]))))
v, S, mu = best_callback(d1, d2, 10); print("\nK = 10: experts", sorted(int(resp[s]) for s in S), "price mu %.4f" % mu)
sup = lev == 0
print("rank correlation of the inconsistency with the distance d1 among Germany's supporters: %.3f; with d2 %.3f" % tuple(__import__("scipy.stats", fromlist=["x"]).spearmanr(xi[sup], d[sup])[0] for d in (d1, d2)))
json.dump(res, open("callback_results.json", "w"))
