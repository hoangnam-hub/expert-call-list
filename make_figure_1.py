"""Figure 1 of the article.  First computes the data (about 30 s), then draws Figure_1.pdf."""
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fast import *
from callback import *
C, A, W = load_lpi(); N, m = len(W), len(C); g, l = C.index("Germany"), C.index("Luxembourg"); resp = np.array([int(r["resp"]) for r in csv.DictReader(open("weights_vanroekel2017.csv"))])
d1 = dist_L(A, W, g); dB = [dist_B(A, W, k) for k in range(m)]; d2 = dB[l]; lead = lambda S: min(margin(d1, dB[k], S) for k in range(m) if k != g)
R = np.random.default_rng(82); cur = []
for K in range(31):
    ra = np.array([lead(R.choice(N, K, replace=False)) for _ in range(1000)]) if K else np.array([lead([])])
    cur.append([K] + [50 * float(x) for x in (best_callback(d1, d2, K)[0], ra.mean(), np.quantile(ra, .05), np.quantile(ra, .95))])
cur = np.array(cur); S = set(best_callback(d1, d2, 10)[1].tolist())
for r in cur[::5]: print("K = %2d  best list %.2f  random %.2f [%.2f, %.2f]" % tuple(r))
sup = np.where(d1 > 0)[0]; sup = sup[np.argsort(d2[sup])]; h = {}; xs, ys = [], []
for s in sup: c = int(50 * d2[s]); h[c] = h.get(c, 0) + 1; xs.append(c + .5); ys.append(h[c])
xs, ys, on = np.array(xs), np.array(ys), np.array([s in S for s in sup]); e = int(np.where(resp[sup] == 36)[0][0])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})
BLUE, GREY = "#1F5AA6", "#8A8A8A"; fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.75), layout="constrained", gridspec_kw=dict(width_ratios=[1.15, 1]))
a.scatter(xs[~on], ys[~on], s=26, facecolors="white", edgecolors=GREY, linewidths=.9, label="Other supporters of Germany (%d)" % (~on).sum()); a.scatter(xs[on], ys[on], s=28, color=BLUE, label="Call list (10)")
a.annotate("Expert 36", xy=(xs[e], ys[e]), xytext=(1.2, 4.4), arrowprops=dict(arrowstyle="-", lw=.7, shrinkB=3))
a.set(xlabel="Shift of weight after which Luxembourg\nis best or tied for this expert (points)", ylabel="Number of experts", xlim=(-.4, 28.6), ylim=(.3, 9.6), yticks=[1, 3, 5, 7]); a.legend(loc="upper right", borderaxespad=0, handletextpad=.2)
b.fill_between(cur[:, 0], cur[:, 3], cur[:, 4], color=GREY, alpha=.25, lw=0); b.plot(cur[:, 0], cur[:, 1], color=BLUE, lw=2); b.plot(cur[:, 0], cur[:, 2], "--", color="#5F5F5F", lw=1.3); b.scatter([10], [cur[10, 1]], s=30, color=BLUE, zorder=3)
b.annotate("Ten calls:\n%+.0f%%" % (100 * (cur[10, 1] / cur[0, 1] - 1)), xy=(10, cur[10, 1]), xytext=(3.2, 2.75), va="center", arrowprops=dict(arrowstyle="-", lw=.7, shrinkB=3))
b.text(20.5, 2.86, "Best call list", color=BLUE, fontsize=8, ha="right"); b.text(29.8, 1.08, "Random experts", color="#4F4F4F", fontsize=8, ha="right")
b.set(xlabel="Number of experts\nwho confirm their weights", ylabel="Safety margin (points)", xlim=(-.6, 30.6), ylim=(0, 3.4), xticks=[0, 10, 20, 30], yticks=[0, 1, 2, 3])
a.set_title("a", loc="left", fontweight="bold", x=-.13); b.set_title("b", loc="left", fontweight="bold", x=-.13); fig.savefig("Figure_1.pdf")
