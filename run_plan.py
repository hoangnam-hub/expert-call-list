"""One optimal transport plan behind the reversal radius of Germany against Luxembourg.

Every expert has a level: 0 = Germany is the unique best, 1 = Germany is not the unique best and
Luxembourg is not a best country, 2 = Luxembourg is a best country.  The plan raises the average level to one
at the smallest average l1 displacement.  Moved mass is placed on the nearest point of the target region,
which lies on its boundary, i.e. on a tie."""
import json
import numpy as np
import csv

res = json.load(open("case_results.json")); C = res["countries"]; N = 107
LEAD, RIV = "Germany", "Luxembourg"
d1 = np.array(res["dL"][LEAD]); d2 = np.array([np.inf if x is None else x for x in res["dB"][RIV]], float)
dLk = np.array(res["dL"][RIV])
start = np.where(d1 > 0, 0, np.where(d2 == 0, 2, 1))     # nominal level of each expert
print("nominal levels: %d experts at 0 (Germany), %d at 1 (neither), %d at 2 (Luxembourg)"
      % tuple((start == l).sum() for l in (0, 1, 2)))
print("average nominal level %.4f; needed 1" % start.mean())

# segments: (unit cost, expert, from level, to level)
seg = []
for s in range(N):
    if start[s] == 2: continue
    if start[s] == 1: seg.append((d2[s], s, 1, 2)); continue
    if d2[s] <= 2 * d1[s]: seg.append((d2[s] / 2, s, 0, 2))
    else:
        seg.append((d1[s], s, 0, 1))
        if np.isfinite(d2[s]): seg.append((d2[s] - d1[s], s, 1, 2))
seg.sort()
need = N - start.sum(); cost = 0.0; plan = []
for u, s, l0, l1 in seg:
    if need <= 1e-12: break
    frac = min(1.0, need / (l1 - l0)); need -= frac * (l1 - l0); cost += frac * u * (l1 - l0)
    plan.append((s, l0, l1, frac, u))
print("reversal radius %.5f" % (cost / N))
full = [p for p in plan if p[3] > 1 - 1e-12]; part = [p for p in plan if p[3] <= 1 - 1e-12]
for (l0, l1) in ((0, 2), (0, 1), (1, 2)):
    k = [p for p in full if (p[1], p[2]) == (l0, l1)]
    print("  moved entirely from level %d to level %d: %d experts, displacements %.4f to %.4f"
          % (l0, l1, len(k), min([p[4] * (l1 - l0) for p in k], default=np.nan), max([p[4] * (l1 - l0) for p in k], default=np.nan)))
for s, l0, l1, frac, u in part:
    print("  split expert %d: fraction %.4f of the mass moved from level %d to level %d (displacement %.4f)" % (s + 1, frac, l0, l1, u * (l1 - l0)))
moved = sum(p[3] for p in plan)
print("experts touched: %d of %d; moved mass %.4f (%.2f experts); all of it sits on a tie" % (len(plan), N, moved / N, moved))
# resulting shares
S_lead = ((start == 0).sum() - sum(p[3] for p in plan if p[1] == 0)) / N
B_riv = ((start == 2).sum() + sum(p[3] for p in plan if p[2] == 2)) / N
print("after the plan: P(Germany unique best) = %.4f, P(Luxembourg a best country) = %.4f" % (S_lead, B_riv))
print("largest displacement of a moved expert %.4f; mean displacement of the moved experts %.4f"
      % (max(p[4] * (p[2] - p[1]) for p in plan), cost / moved))

# which criteria change for the moved experts: solve the projection again and report the mean change per criterion
W = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open("weights_vanroekel2017.csv")))[1:]]); W /= W.sum(1, keepdims=True)
rows = list(csv.reader(open("lpi2016_top15.csv")))[1:]
sc = {r[0]: dict(zip(["C", "I", "IS", "S", "TT", "T"], map(float, r[3:]))) for r in rows}
A = np.array([[sc[c][k] for k in ["C", "I", "S", "T", "TT", "IS"]] for c in C]); n = 6
from scipy.optimize import linprog
def project(w0, G, h):
    c = np.r_[np.zeros(n), np.ones(n)]
    A_ub = np.block([[np.eye(n), -np.eye(n)], [-np.eye(n), -np.eye(n)]]); b_ub = np.r_[w0, -w0]
    A_ub = np.vstack([A_ub, np.c_[G, np.zeros((G.shape[0], n))]]); b_ub = np.r_[b_ub, h]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(n), np.zeros(n)][None, :], b_eq=[1.0], bounds=[(0, None)] * (2 * n), method="highs")
    return r.x[:n], r.fun
i, k = C.index(LEAD), C.index(RIV)
G = np.array([A[j] - A[k] for j in range(len(C)) if j != k])          # Luxembourg at least as good as every other country
chg = []
for s, l0, l1, frac, u in plan:
    if l1 == 2:
        x, d = project(W[s], G, np.zeros(len(G))); assert abs(d - d2[s]) < 1e-8
        chg.append(frac * (x - W[s]))
print("criteria C, I, S, T, TT, IS: total weight change of the experts moved to Luxembourg, per expert moved:",
      np.round(np.sum(chg, 0) / sum(p[3] for p in plan if p[2] == 2), 4))
