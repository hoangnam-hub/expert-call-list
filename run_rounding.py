"""Published scores have two decimals: redraw each score uniformly within +-0.005 and recompute the main results."""
import numpy as np, csv
from drsmaa import *
W = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open('weights_vanroekel2017.csv')))[1:]]); W /= W.sum(1, keepdims=True)
rows = list(csv.reader(open('lpi2016_top15.csv')))[1:]
sc = {r[0]: dict(zip(["C","I","IS","S","TT","T"], map(float, r[3:]))) for r in rows}
C = ["Germany","Luxembourg","Sweden","Netherlands","Singapore","Belgium","Austria","UK","Hong Kong","United States"]
A0 = np.array([[sc[c][k] for k in ["C","I","S","T","TT","IS"]] for c in C])

def reversal(c1, c2):
    seg = []
    for a, b in zip(c1, c2):
        if b <= 2 * a: seg.append((b / 2, 2.0))
        else:
            seg.append((a, 1.0))
            if np.isfinite(b): seg.append((b - a, 1.0))
    need, cost = float(len(c1)), 0.0
    for u, q in sorted(seg):
        t = min(q, need); cost += t * u; need -= t
        if need <= 1e-12: break
    return cost / len(c1)

def results(A):
    V = W @ A.T; n = np.bincount(V.argmax(1), minlength=len(C))
    d1 = dist_to_L(A, W, 0); d2 = dist_to_B(A, W, 1); dl_lu = dist_to_L(A, W, 1)
    pair = lambda i, k: int((V[:, i] > V[:, k]).sum())
    return [n[0], n[1], n[2], breakdown_radius(d1, .5), reversal(d1, d2), breakdown_radius(d1, .1), breakdown_radius(dl_lu, .1),
            pair(2, 3), pair(3, 1), pair(1, 2)]

names = ["DE wins","LU wins","SE wins","DE eps*(1/2)","reversal DE-LU","DE eps*(.1)","LU eps*(.1)","SE>NL","NL>LU","LU>SE"]
rng = np.random.default_rng(3)
R = np.array([results(A0 + rng.uniform(-.005, .005, A0.shape)) for _ in range(300)])
base = results(A0)
for j, nm in enumerate(names):
    print(f"{nm:15s} published {base[j]:.4f}  min {R[:,j].min():.4f}  2.5% {np.percentile(R[:,j],2.5):.4f}  97.5% {np.percentile(R[:,j],97.5):.4f}  max {R[:,j].max():.4f}")
cyc = (R[:,7] > 53.5) & (R[:,8] > 53.5) & (R[:,9] > 53.5)
print("share of draws with the SE>NL>LU>SE cycle:", cyc.mean(), "| reverse cycle:", ((R[:,7] < 53.5) & (R[:,8] < 53.5) & (R[:,9] < 53.5)).mean())
