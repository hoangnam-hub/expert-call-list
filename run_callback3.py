"""Average case.  True weights -> stated weights with expert-specific error sizes.  K of N experts are asked again and then
state their true weights.  Two uses of the calls are separated:
 (a) stress test: does the leader still lead after the calls?  How often is a verdict that survives the calls true?
 (b) revision: the tally is recomputed from the new answers.  How often is its leader the true leader (ties share credit)?
Strategies: random; largest true error size first (the best that any consistency check could do); the call-back rule of the
paper (one-sided: only experts whose defection hurts the leader); balanced list (half the calls to the leader's supporters
nearest to the rival, half to the rival's supporters nearest to the leader); sequential rules: call the list first and announce the
leader if it survives, otherwise call as many of the rival's closest supporters and count again ("within K": K/2 + K/2 calls, never
more than K; "K + K": up to 2K calls, compared with a balanced list of 2K).  Standard errors are binomial."""
import json, sys
import numpy as np
from fast import *
from callback import *
T, K, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed); N, m, n = 30, 4, 4; names = ["none", "random", "largest errors", "call-back rule", "balanced", "balanced 2K"]
seq = {"sequential within K": K // 2, "sequential K + K": K}; sq = {q: np.zeros(3) for q in seq}; keep = []
rev = np.zeros(6); sur = np.zeros(6); good = np.zeros(6); allconf = np.zeros(6); goodconf = np.zeros(6); tot = 0
while tot < T:
    A = rng.random((m, n)); W0 = rng.dirichlet(np.ones(n) * 2, N); sg = rng.uniform(0.0, 0.5, N)
    W = (1 - sg[:, None]) * W0 + sg[:, None] * rng.dirichlet(np.ones(n) * 2, N)
    t = shares(A, W0); b = shares(A, W); i = int(b.argmax()); so = np.sort(b)
    if (t == t.max()).sum() > 1 or so[-1] == so[-2] or so[-1] - so[-2] > 0.2: continue
    e1 = dist_L(A, W, i)
    if not np.isfinite(e1).all(): continue
    eB = [dist_B(A, W, k) if k != i else None for k in range(m)]; k = int(np.argmin([margin(e1, eB[q]) if q != i else np.inf for q in range(m)]))
    toL = dist_B(A, W, i); lead_s = np.where(e1 > 0)[0]; riv_s = np.where((eB[k] <= 0))[0]
    a_ = lead_s[np.argsort(eB[k][lead_s])]; r_ = riv_s[np.argsort(toL[riv_s])]; h = K // 2; bal = np.r_[a_[:h], r_[:K - h]]; bal2 = np.r_[a_[:K], r_[:K]]
    sets = [np.array([], int), rng.choice(N, K, replace=False), np.argsort(-sg)[:K], best_callback(e1, eB[k], K)[1], bal, bal2]
    tot += 1; tl = int(t.argmax()); win = (W @ A.T).argmax(1)
    for j, S in enumerate(sets):
        W2 = W.copy(); S = np.asarray(S, int); W2[S] = W0[S]; b2 = shares(A, W2); top = np.where(b2 >= b2.max() - 1e-12)[0]
        rev[j] += (tl in top) / len(top); s_ = len(top) == 1 and top[0] == i; sur[j] += s_; good[j] += s_ and tl == i
        c_ = ((W2 @ A.T).argmax(1)[S] == win[S]).all(); allconf[j] += c_; goodconf[j] += c_ and tl == i
        rec = [s_, tl == i, (tl in top) / len(top)] if j == 0 else rec + [s_, (tl in top) / len(top)]
    for q, h_ in seq.items():
        S = np.asarray(best_callback(e1, eB[k], h_)[1], int); W2 = W.copy(); W2[S] = W0[S]; b2 = shares(A, W2); top = np.where(b2 >= b2.max() - 1e-12)[0]; used = h_; passed = len(top) == 1 and top[0] == i
        if not passed:
            S = np.r_[S, r_[:h_]]; used = h_ + min(h_, len(r_)); W2[S] = W0[S]; b2 = shares(A, W2); top = np.where(b2 >= b2.max() - 1e-12)[0]
        sq[q] += [(tl in top) / len(top), used, passed]; rec = rec + [passed, (tl in top) / len(top)]
    keep.append(rec)
res = {nm: dict(revision=rev[j] / T, survives=sur[j] / T, true_if_survives=good[j] / max(sur[j], 1), all_confirm=allconf[j] / T, true_if_all_confirm=goodconf[j] / max(allconf[j], 1)) for j, nm in enumerate(names)}
print("K = %d of %d, %d close panels" % (K, N, T)); print("%-16s revised tally right | verdict survives | right if it survives | all confirm | right if all confirm" % "")
for nm in names: r = res[nm]; print("%-16s %.3f                 | %.3f            | %.3f                | %.3f       | %.3f" % (nm, r["revision"], r["survives"], r["true_if_survives"], r["all_confirm"], r["true_if_all_confirm"]))
se = lambda p, n_: float(np.sqrt(p * (1 - p) / max(n_, 1)))
print("standard errors of 'right if it survives':", {nm: round(se(res[nm]["true_if_survives"], sur[j]), 4) for j, nm in enumerate(names)}); print("panels in which the verdict survives:", {nm: int(sur[j]) for j, nm in enumerate(names)})
for q in seq: v = sq[q] / T; print("%-20s count right %.3f (s.e. %.3f), calls used on average %.2f, passed at once %.3f" % (q, v[0], se(v[0], T), v[1], v[2])); res[q] = dict(revision=v[0], calls=v[1], passed=v[2])
json.dump(res, open("callback_average_K%d.json" % K, "w")); np.savetxt("callback_panels_K%d.csv" % K, np.array(keep, float), delimiter=",", fmt="%.4g")
