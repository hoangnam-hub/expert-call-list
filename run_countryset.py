"""Does the restriction to the ten highest-ranked countries matter?  Repeat the nominal analysis with the
countries ranked 11 to 15 added (Switzerland, Japan, Canada, United Arab Emirates, Finland)."""
import csv
import numpy as np
from scipy.optimize import linprog
W = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open("weights_vanroekel2017.csv")))[1:]]); W /= W.sum(1, keepdims=True)
rows = list(csv.reader(open("lpi2016_top15.csv")))[1:]
names = [r[0] for r in rows]
sc = {r[0]: dict(zip(["C", "I", "IS", "S", "TT", "T"], map(float, r[3:]))) for r in rows}
A = np.array([[sc[c][k] for k in ["C", "I", "S", "T", "TT", "IS"]] for c in names])
for m in (10, 15):
    order = sorted(range(15), key=lambda j: -float(rows[j][1]))[:m]          # by published LPI score
    V = W @ A[order].T; win = V.argmax(1)
    print(m, "countries: winners", {names[order[j]]: int((win == j).sum()) for j in range(m) if (win == j).any()})
# can one of the five added countries be first for any weight vector at all?
for j in range(10, 15):
    G = np.array([A[k] - A[j] for k in range(15) if k != j])                 # (a_k - a_j)'w <= 0 for all k
    r = linprog(np.zeros(6), A_ub=G, b_ub=np.zeros(len(G)), A_eq=np.ones((1, 6)), b_eq=[1.0], bounds=[(0, None)] * 6, method="highs")
    dom = [names[k] for k in range(10) if (A[k] >= A[j]).all() and (A[k] > A[j]).any()]
    print("%-12s can be first for some weights: %s; dominated on every component by: %s" % (names[j], r.status == 0, ", ".join(dom) or "none"))
