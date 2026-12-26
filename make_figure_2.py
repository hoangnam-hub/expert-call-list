"""Figure 2 of the article (logistics panel).  (a) The function of Theorem 2(a) for 0, 5, 10 and 20 calls; its maximum is the safety margin
against Luxembourg after the best calls.  (b) Safety margin of Germany against every rival after the calls on the RECALL list."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fast import *
from callback import *
from verdict import best_verdict
C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg")
d1 = dist_L(A, W, g); dB = {k: dist_B(A, W, k) for k in range(m) if k != g}; d2 = dB[l]
def value(mu, K):
    phi, gain = terms(d1, d2, mu); return mu - (phi.sum() - np.sort(gain)[::-1][:K].sum()) / N
f = np.isfinite(d2); M = np.unique(np.r_[0.0, d1, d2[f] / 2, d2[f] - d1[f]]); grid = np.unique(np.r_[np.linspace(0, .3, 1201), M[M <= .3]]); Ks = (0, 5, 10, 20)
F = {K: np.array([value(x, K) for x in grid]) for K in Ks}; best = {K: best_callback(d1, d2, K) for K in Ks}
for K in Ks:
    v, mu = (margin(d1, d2), M[np.argmax([value(x, 0) for x in M])]) if K == 0 else (best[K][0], best[K][2]); best[K] = (v, mu)
    print("K = %2d: maximum %.3f points at the multiplier %.2f points (grid %.3f); multipliers to test: %d" % (K, 50 * v, 50 * mu, 50 * F[K].max(), len(M)))
T = []; failed = []
for K in range(54):
    q = best_verdict(d1, dB, K) if K else dict(S=[], check=True); T.append([margin(d1, dB[k], q["S"]) for k in dB]); failed += [] if q["check"] else [K]
T = 50 * np.array(T); names = [C[k] for k in dB]; print("check fails for K in", failed, "(K = 1, ..., 53); Luxembourg is the closest rival for every K:", bool((T.argmin(1) == names.index("Luxembourg")).all()))
print("five other rivals can still catch up for K up to", max(K for K in range(54) if np.isfinite(T[K][names.index("Belgium")]))); print("K = 0, 10, 53:", [dict(zip(names, T[K].round(2).tolist())) for K in (0, 10, 53)])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})
BLUE, TXT = "#1F5AA6", "#4F4F4F"; fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained")
for K, c, s in ((20, "#0B2A52", "-"), (10, BLUE, "-"), (5, "#5F93CF", "-"), (0, "#6B6B6B", "--")):
    v, mu = best[K]; on = F[K] >= 0; a.plot(50 * grid[on], 50 * F[K][on], s, color=c, lw=2 if K == 10 else 1.4, label="%d calls: %.2f" % (K, 50 * v)); a.plot(50 * mu, 50 * v, "o", ms=5, color=c, zorder=3)
a.set(xlabel="Multiplier μ (points)", ylabel="Function in Theorem 2 (points)", xlim=(-.3, 15.3), ylim=(-.05, 3.45), yticks=[0, 1, 2, 3], xticks=[0, 5, 10, 15]); a.legend(loc="upper left", borderaxespad=0, handlelength=1.8)
sty = {"Luxembourg": (BLUE, "-", 2), "Sweden": ("#B35900", "--", 1.4), "Netherlands": ("#6B6B6B", "-.", 1.4), "Singapore": ("#2B2B2B", ":", 1.6)}
for n, (c, s, w) in sty.items(): b.plot(range(54), T[:, names.index(n)], s, color=c, lw=w)
for n, x, y, ha in (("Luxembourg (closest rival)", 53, .8, "right"), ("Sweden", 53, 7.4, "right"), ("Netherlands", 53, 10.3, "right"), ("Singapore", 40, 14.6, "right")): b.text(x, y, n, color=sty[n.split(" (")[0]][0], fontsize=8, ha=ha)
b.set(xlabel="Number of calls K", ylabel="Safety margin (points)", xlim=(-1.2, 54.2), ylim=(0, 18.5), xticks=[0, 10, 20, 30, 40, 50], yticks=[0, 5, 10, 15])
a.set_title("a", loc="left", fontweight="bold", x=-.13); b.set_title("b", loc="left", fontweight="bold", x=-.13)
fig.savefig("Figure_2.pdf")
