"""Figure 3 of the article (simulated panels).  Reads verdict_panels.csv (written by run_verdict.py) and callback_average_K4.json and
callback_average_K8.json (written by run_callback3.py); these three files are included.  (a) Share of the optimal safety margin that simpler
lists of ten experts reach in 200 random panels, each curve sorted from the best to the worst panel.  (b) Close decisions with known true
weights: how often the winner stays first after the calls, and how often it is then the true winner."""
import csv, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = [r for r in csv.DictReader(open("verdict_panels.csv")) if float(r["calls"]) == 10]; val = lambda k: np.array([float(r[k]) for r in rows]); opt = val("recall"); n = len(rows)
share = {k: np.sort(100 * val(k) / opt)[::-1] for k in ("closest_rival_list", "simple_rule", "random")}
for k, v in share.items(): print("%-19s panels %d; optimal in %.0f%%; below 90%% of the optimum in %.0f%%; median %.0f%%, smallest %.1f%%" % (k, n, 100 * (v > 100 - 1e-4).mean(), 100 * (v < 90).mean(), np.median(v), v.min()))
R = {K: json.load(open("callback_average_K%d.json" % K)) for K in (4, 8)}
LISTS = {"call-back rule": "Best call list", "balanced": "Balanced list", "largest errors": "Largest typical errors", "random": "Random experts"}
for k, t in LISTS.items(): print("%-23s" % t, [(K, round(100 * R[K][k]["survives"], 1), round(100 * R[K][k]["true_if_survives"], 1)) for K in R])
print("no calls", [round(100 * R[K]["none"]["true_if_survives"], 1) for K in R])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})
BLUE = "#1F5AA6"; fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained"); x = 100 * (np.arange(n) + .5) / n
a.plot([0, 100], [100, 100], color=BLUE, lw=2.4, label="RECALL (optimal)")
for k, c, s, t in (("closest_rival_list", "#0B2A52", "-.", "Closest rival only"), ("simple_rule", "#B35900", "--", "Closest supporters"), ("random", "#6B6B6B", ":", "Random experts")): a.plot(x, share[k], s, color=c, lw=1.6, label=t)
a.legend(loc="lower left", borderaxespad=.2, handlelength=2, labelspacing=.3)
a.set(xlabel="Panels, from best to worst (%)", ylabel="Share of the optimal\nsafety margin (%)", xlim=(-1, 101), ylim=(0, 106), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
mk = {"call-back rule": ("o", BLUE), "balanced": ("s", "#B35900"), "largest errors": ("^", "#4F4F4F"), "random": ("D", "#8A8A8A")}
b.axhline(100 * np.mean([R[K]["none"]["true_if_survives"] for K in R]), color="#8A8A8A", lw=.9, ls="--")
for k, (m, c) in mk.items():
    p = [(100 * R[K][k]["survives"], 100 * R[K][k]["true_if_survives"]) for K in (4, 8)]; b.plot(*zip(*p), "-", color=c, lw=1.1); b.plot(*p[0], m, ms=6, mfc="white", mec=c, mew=1.3); b.plot(*p[1], m, ms=6, color=c)
for t, x_, y_, c, ha in (("Best call list", 60.5, 97.2, BLUE, "left"), ("Balanced list", 83.6, 92.6, "#B35900", "right"), ("Largest typical errors", 82, 88.6, "#4F4F4F", "right"), ("Random experts", 100.8, 81.5, "#6B6B6B", "right"), ("8 calls", 53.6, 99.3, BLUE, "center"), ("4 calls", 66.8, 94.2, BLUE, "left"), ("No calls", 49, 81.5, "#6B6B6B", "left")): b.text(x_, y_, t, color=c, fontsize=8, ha=ha)
b.set(xlabel="Winner stays first (%)", ylabel="Winner is correct\nif it stays first (%)", xlim=(48, 101), ylim=(78, 101), xticks=[50, 60, 70, 80, 90, 100], yticks=[80, 85, 90, 95, 100])
a.set_title("a", loc="left", fontweight="bold", x=-.13); b.set_title("b", loc="left", fontweight="bold", x=-.13)
fig.savefig("Figure_3.pdf")
