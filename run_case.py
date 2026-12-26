import numpy as np, csv, json, time
from drsmaa import *
W6 = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open('weights_vanroekel2017.csv')))[1:]])   # C,I,S,T,TT,IS
rows = list(csv.reader(open('lpi2016_top15.csv')))[1:]
top10 = ["Germany","Luxembourg","Sweden","Netherlands","Singapore","Belgium","Austria","UK","Hong Kong","United States"]
sc = {r[0]: dict(zip(["C","I","IS","S","TT","T"], map(float, r[3:]))) for r in rows}
order = ["C","I","S","T","TT","IS"]                                   # same order as the weight columns
A = np.array([[sc[c][k] for k in order] for c in top10]); m, n = A.shape; N = len(W6)
What = W6 / W6.sum(1, keepdims=True)                                  # remove 1e-6 rounding in the printed weights
bhat = nominal_shares(A, What); win, _ = winners(A, What)
print("nominal shares:", dict(zip(top10, np.round(bhat, 4)))); print("counts:", np.bincount(win, minlength=m))
# margins of the winner
V = What @ A.T; srt = np.sort(V, 1); print("smallest winner margins:", np.round(np.sort(srt[:, -1] - srt[:, -2])[:8], 4))
t = time.time()
dL = {i: dist_to_L(A, What, i) for i in range(m) if bhat[i] > 0}
dB = {i: dist_to_B(A, What, i) for i in range(m)}
print("distance LPs done in %.1fs" % (time.time() - t))
res = {"countries": top10, "bhat": bhat.tolist(), "dL": {top10[i]: dL[i].tolist() for i in dL}, "dB": {top10[i]: dB[i].tolist() for i in dB}}
json.dump(res, open('case_results.json', 'w'))
print("\nphi-divergence (chi2) intervals")
for rho in [0.05, 0.1, 0.25]:
    print(f" rho={rho}:", {top10[i]: tuple(np.round(phi_interval(bhat[i], rho), 3)) for i in range(m) if bhat[i] > 0})
print(" KL rho=0.1:", {top10[i]: tuple(np.round(phi_interval(bhat[i], 0.1, 'kl'), 3)) for i in range(m) if bhat[i] > 0})
print("\nWasserstein (l1) intervals")
for eps in [0.01, 0.02, 0.05, 0.1, 0.2]:
    print(f" eps={eps}:", {top10[i]: (round(1 - V_C(dL[i], eps), 3) if i in dL else 0.0, round(V_C(dB[i], eps), 3)) for i in range(m)})
print("\nupper index: smallest eps at which a never-winning country can be first for some mass: min dist to B_i")
for i in range(m): print(f"  {top10[i]:14s} min dB = {dB[i].min():.4f}  mean dB = {dB[i].mean():.4f}")
print("\nbreakdown radii")
for i in dL:
    taus = [t for t in [0.05, 0.1, 0.25, 0.5, 2/3] if t <= bhat[i]]
    print(f"  {top10[i]:12s}", {round(t, 3): round(breakdown_radius(dL[i], t), 4) for t in taus})
print("\npositive distances to L_i (sorted):")
for i in dL: print(f"  {top10[i]:12s} n={int((dL[i]>0).sum())}", np.round(np.sort(dL[i][dL[i] > 0]), 3))
