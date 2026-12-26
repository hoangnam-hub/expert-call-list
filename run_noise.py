"""Conventional sensitivity analysis: random noise on the expert weights, same mean l1 error as the radius."""
import numpy as np, csv, json, sys
from drsmaa import V_C
res = json.load(open('case_results.json')); C = res['countries']
W = np.array([[float(x) for x in r[1:7]] for r in list(csv.reader(open('weights_vanroekel2017.csv')))[1:]]); W /= W.sum(1, keepdims=True)
rows = list(csv.reader(open('lpi2016_top15.csv')))[1:]
sc = {r[0]: dict(zip(["C","I","IS","S","TT","T"], map(float, r[3:]))) for r in rows}
A = np.array([[sc[c][k] for k in ["C","I","S","T","TT","IS"]] for c in C]); N = len(W)
R = 4000                                   # draws per expert
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1

def draw(model, x):
    rng = np.random.default_rng(SEED)
    if model == 'mix':                     # move a fraction x towards a uniform random weight vector
        u = rng.dirichlet(np.ones(6), size=(R, N)); return (1 - x) * W + x * u
    if model == 'lognormal':               # multiplicative noise, renormalised
        V = W * np.exp(x * rng.standard_normal((R, N, 6)))
    if model == 'dirichlet':               # Dirichlet centred at the expert, concentration 1/x
        V = rng.standard_gamma(W / x + 1e-12, size=(R, N, 6))
    return V / V.sum(2, keepdims=True)

err = lambda P: np.abs(P - W).sum(2).mean()

def calibrate(model, eps):
    if model == 'mix':
        x = eps / err(draw(model, 1.0)); return draw(model, x) if x <= 1 else None
    lo, hi = 1e-6, 5.0
    if err(draw(model, hi)) < eps: return None
    for _ in range(28):
        mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if err(draw(model, mid)) < eps else (lo, mid)
    return draw(model, lo)

def shares(P):
    V = P.reshape(-1, 6) @ A.T
    return np.bincount(V.argmax(1), minlength=len(C)) / len(V)

models = ['mix', 'lognormal', 'dirichlet']
names = ['Germany', 'Luxembourg', 'Sweden', 'Netherlands', 'Singapore']
dL = np.array(res['dL']['Germany']); dB = {c: np.array(res['dB'][c], float) for c in names[1:]}
out = {}
for eps in [0.01, 0.0174, 0.0248, 0.05, 0.10, 0.20]:
    out[eps] = {}
    print(f"eps={eps}: worst-case lower DE {1-V_C(dL,eps):.3f}; upper", {c[:3]: round(V_C(dB[c], eps), 3) for c in dB})
    for m in models:
        P = calibrate(m, eps); b = shares(P); out[eps][m] = b.tolist()
        print(f"   {m:10s} err {err(P):.4f}", {c[:3]: round(float(b[C.index(c)]), 3) for c in names})
        assert b[0] >= 1 - V_C(dL, eps) - 0.005 and all(b[C.index(c)] <= V_C(dB[c], eps) + 0.005 for c in dB)
# error at which noise removes Germany's majority / lets a rival draw level
reach = {m: float(err(draw(m, 1.0 if m == 'mix' else 5.0))) for m in models}
print("largest mean error each model can produce:", {m: round(v, 3) for m, v in reach.items()})
for m in models:
    top = 0.999 * reach[m]
    grid = [e for e in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2] if e < top] + [top]
    for label, f in [("DE below 1/2", lambda b: b[0] < 0.5), ("rival level with DE", lambda b: b[1:].max() >= b[0])]:
        found = None; prev = 0.0
        for eps in grid:
            if f(shares(calibrate(m, eps))):
                lo, hi = prev, eps
                for _ in range(8):
                    mid = (lo + hi) / 2; lo, hi = (lo, mid) if f(shares(calibrate(m, mid))) else (mid, hi)
                found = hi; break
            prev = eps
        out.setdefault('thresholds', {}).setdefault(m, {})[label] = found
        print(m, label, "at eps =", None if found is None else round(found, 3), "| searched up to", round(top, 3))
    print(m, "shares at largest error:", np.round(shares(calibrate(m, top))[:5], 3))
json.dump(out, open(f'noise_results_{SEED}.json', 'w'))
