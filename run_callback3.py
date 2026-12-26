"""Average case.  True weights -> stated weights with expert-specific error sizes.  K of N experts are asked again and then
state their true weights.  Two uses of the calls are separated:
 (a) stress test: does the leader still lead after the calls?  How often is a verdict that survives the calls true?
 (b) revision: the tally is recomputed from the new answers.  How often is its leader the true leader (ties share credit)?
Strategies: random; largest true error size first (the best that any consistency check could do); the call-back rule of the
paper (one-sided: only experts whose defection hurts the leader); balanced list (half the calls to the leader's supporters
nearest to the rival, half to the rival's supporters nearest to the leader)."""
import json, sys
import numpy as np
from fast import *
from callback import *
T, K, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed); N, m, n = 30, 4, 4; names = ["none", "random", "largest errors", "call-back rule", "balanced"]
rev = np.zeros(5); sur = np.zeros(5); good = np.zeros(5); allconf = np.zeros(5); goodconf = np.zeros(5); tot = 0
while tot < T:
    A = rng.random((m, n)); W0 = rng.dirichlet(np.ones(n) * 2, N); sg = rng.uniform(0.0, 0.5, N)
    W = (1 - sg[:, None]) * W0 + sg[:, None] * rng.dirichlet(np.ones(n) * 2, N)
    t = shares(A, W0); b = shares(A, W); i = int(b.argmax()); so = np.sort(b)
    if (t == t.max()).sum() > 1 or so[-1] == so[-2] or so[-1] - so[-2] > 0.2: continue
    e1 = dist_L(A, W, i)
    if not np.isfinite(e1).all(): continue
    eB = [dist_B(A, W, k) if k != i else None for k in range(m)]; k = int(np.argmin([margin(e1, eB[q]) if q != i else np.inf for q in range(m)]))
    toL = dist_B(A, W, i); lead_s = np.where(e1 > 0)[0]; riv_s = np.where((eB[k] <= 0))[0]
    a_ = lead_s[np.argsort(eB[k][lead_s])]; r_ = riv_s[np.argsort(toL[riv_s])]; h = K // 2; bal = np.r_[a_[:h], r_[:K - h]]
    sets = [np.array([], int), rng.choice(N, K, replace=False), np.argsort(-sg)[:K], best_callback(e1, eB[k], K)[1], bal]
    tot += 1; tl = int(t.argmax()); win = (W @ A.T).argmax(1)
    for j, S in enumerate(sets):
        W2 = W.copy(); S = np.asarray(S, int); W2[S] = W0[S]; b2 = shares(A, W2); top = np.where(b2 >= b2.max() - 1e-12)[0]
        rev[j] += (tl in top) / len(top); s_ = len(top) == 1 and top[0] == i; sur[j] += s_; good[j] += s_ and tl == i
        c_ = ((W2 @ A.T).argmax(1)[S] == win[S]).all(); allconf[j] += c_; goodconf[j] += c_ and tl == i
res = {nm: dict(revision=rev[j] / T, survives=sur[j] / T, true_if_survives=good[j] / max(sur[j], 1), all_confirm=allconf[j] / T, true_if_all_confirm=goodconf[j] / max(allconf[j], 1)) for j, nm in enumerate(names)}
print("K = %d of %d, %d close panels" % (K, N, T)); print("%-16s revised tally right | verdict survives | right if it survives | all confirm | right if all confirm" % "")
for nm in names: r = res[nm]; print("%-16s %.3f                 | %.3f            | %.3f                | %.3f       | %.3f" % (nm, r["revision"], r["survives"], r["true_if_survives"], r["all_confirm"], r["true_if_all_confirm"]))
json.dump(res, open("callback_average_K%d.json" % K, "w"))
