"""Common bias: every expert moves up to t of weight from criterion j to criterion l (all 30 ordered pairs)."""
exec(open('run_noise.py').read().split("def draw")[0])
crit = ["C","I","S","T","TT","IS"]
def shifted(j, l, t):
    V = W.copy(); d = np.minimum(t, V[:, j]); V[:, j] -= d; V[:, l] += d
    return V, 2 * d.mean()
def shares(V): return np.bincount((V @ A.T).argmax(1), minlength=len(C)) / len(V)
for label, f in [("DE below 1/2", lambda b: b[0] < 0.5), ("rival level with DE", lambda b: b[1:].max() >= b[0])]:
    hits = []
    for j in range(6):
        for l in range(6):
            if j == l: continue
            for t in np.arange(0.0002, 1.0, 0.0002):
                V, e = shifted(j, l, t)
                if f(shares(V)):
                    hits.append((e, crit[j], crit[l], np.round(shares(V)[:3], 3))); break
    hits.sort(key=lambda h: h[0])
    print(label, ": directions that succeed", len(hits), "of 30; smallest mean errors:")
    for h in hits[:4]: print("   %.4f  from %s to %s, shares DE/LU/SE" % h[:3], h[3])
