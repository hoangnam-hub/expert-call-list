"""The verdict as a whole (all rivals at once).
1. integer program and optimality check against a complete enumeration of all lists, objective = smallest margin over all rivals;
2. the 200 random panels of Section 4.6: how often the check holds, size of the gap, gain of best, random and nearest-first lists
   (written to verdict_panels.csv for Figure 3);
3. the logistics panel and the aviation panel; 4. whole moves (nobody split); 5. the small example of the article;
6. infinite bound U(K): the example with seven experts and random panels against complete enumeration."""
import itertools, time
import numpy as np
from fast import *
from callback import *
from verdict import *

print("1. small random panels")
rng = np.random.default_rng(91); n = chk = differ = infs = wrong = 0; worst = 0.0
for _ in range(500):
    m = int(rng.integers(3, 6)); nc = int(rng.integers(3, 5)); N = int(rng.integers(4, 11)); A, W = random_panel(rng, m, nc, N, alpha=float(rng.choice([0.5, 1.0, 3.0])))
    b = shares(A, W); i = int(b.argmax())
    if (b == b[i]).sum() > 1: continue
    e1 = dist_L(A, W, i)
    if not np.isfinite(e1).all(): continue
    eB = {k: dist_B(A, W, k) for k in range(m) if k != i}
    for K in range(1, min(N, 5)):
        br = max(lead(e1, eB, T) for T in itertools.combinations(range(N), K)); q = best_verdict(e1, eB, K, always_solve=True); q0 = best_verdict(e1, eB, K)
        if np.isinf(br) or np.isinf(q["value"]): infs += 1; assert np.isinf(br) == np.isinf(q["value"]); continue
        n += 1; worst = max(worst, abs(br - q["value"]), abs(br - q0["value"])); chk += q0["check"]; wrong += q0["check"] and abs(q0["start"] - br) > 1e-9; differ += abs(q0["start"] - br) > 1e-9
print("   %d comparisons with a finite margin (%d infinite, all recognised); largest difference %.1e; check holds in %d, wrongly in %d; list against the closest rival not optimal in %d" % (n, infs, worst, chk, wrong, differ))

print("2. random panels, N = 50, m = 6, n = 4 (panels of run_callback2.py), smallest margin over all rivals")
rng = np.random.default_rng(83); R = {K: [] for K in (5, 10)}; cnt = hit = 0; tm = []; sizes = []; gap = 0.0
while cnt < 200:
    A, W = random_panel(rng, 6, 4, 50, alpha=float(rng.choice([0.5, 1.0, 3.0]))); b = shares(A, W); i = int(b.argmax())
    if (b == b[i]).sum() > 1: continue
    e1 = dist_L(A, W, i)
    if not np.isfinite(e1).all(): continue
    al = [dist_B(A, W, k) for k in range(6)]; ms = [margin(e1, al[k]) if k != i else np.inf for k in range(6)]; k = int(np.argmin(ms))
    if not np.isfinite(al[k]).any() or ms[k] < 1e-6: continue
    cnt += 1; eB = {q: al[q] for q in range(6) if q != i}; near = np.argsort(np.where(levels(e1, al[k]) == 0, al[k], np.inf), kind="stable")
    for K in R:
        rd = np.mean([lead(e1, eB, rng.choice(50, K, replace=False)) for _ in range(20)]); t0 = time.time(); q = best_verdict(e1, eB, K); t1 = time.time() - t0
        if q["solved"]: tm.append(t1); sizes.append(q["size"]); hit += abs(q["search"] - q["value"]) < 1e-10; gap = max(gap, q["bound"] - q["value"])
        R[K].append([q["value"] / ms[k], q["start"] / ms[k], q["upper"] / ms[k], rd / ms[k], lead(e1, eB, near[:K]) / ms[k], q["check"], abs(q["start"] - q["value"]) < 1e-10, abs(q["upper"] - q["value"]) < 1e-10])
np.savetxt("verdict_panels.csv", np.vstack([np.c_[np.full(200, K), np.array(R[K], float)] for K in R]), delimiter=",", fmt="%.6g", comments="",
           header="calls,recall,closest_rival_list,upper_bound,random,simple_rule,check,closest_rival_list_optimal,bound_attained")     # factors: margin after the calls / margin before
for K in R:
    a = np.array(R[K], float); f = a[:, 1] / a[:, 0]; g = a[:, 4] / a[:, 0]; u = a[:, 1] / a[:, 2]; no = a[:, 5] == 0
    print("   K = %2d: best factor median %.2f, quartiles %.2f and %.2f; random median %.2f; nearest-first median %.2f" % (K, np.median(a[:, 0]), *np.quantile(a[:, 0], [.25, .75]), np.median(a[:, 3]), np.median(a[:, 4])))
    print("           check holds in %d of 200; list against the closest rival is optimal in %d; where the check fails: value / upper bound median %.3f, minimum %.3f; value / optimum median %.3f, minimum %.3f" % (a[:, 5].sum(), a[:, 6].sum(), np.median(u[no]) if no.any() else 1, u.min(), np.median(f[no]) if no.any() else 1, f.min()))
    print("           nearest-first optimal in %.0f%%; loses more than a tenth in %.0f%%; minimum share %.3f" % (100 * (g > 1 - 1e-9).mean(), 100 * (g < .9).mean(), g.min()))
print("   integer programs solved: %d; time median %.2f s, longest %.2f s; largest number of prices %d, of active rivals %d; swap search already optimal in %d; largest difference to the proved bound %.1e" % (len(tm), np.median(tm), max(tm), max(s[0] for s in sizes), max(s[2] for s in sizes), hit, gap))

print("3. logistics panel")
C, A, W = load_lpi(); d1 = dist_L(A, W, 0); dB = {k: dist_B(A, W, k) for k in range(1, 10)}
bad = [K for K in range(1, 54) if not best_verdict(d1, dB, K)["check"]]; print("   check fails for K in", bad, "(K = 1, ..., 53)")
print("4. margins in points if every expert keeps one weight vector (fractional margin in brackets)")
for k in (1, 2, 3, 4, 5): print("   %-12s %.4f (%.4f)" % (C[k], 50 * whole_margin(d1, dB[k]), 50 * margin(d1, dB[k])))
S10 = best_callback(d1, dB[1], 10)[1]; print("   after the ten calls: %.4f (%.4f)" % (50 * min(whole_margin(d1, d2, S10) for d2 in dB.values()), 50 * lead(d1, dB, S10)))
dif = [50 * (whole_margin(d1, dB[1], S) - margin(d1, dB[1], S)) for S in (best_callback(d1, dB[1], K)[1] for K in range(1, 54))]; print("   largest difference after 1 to 53 calls: %.4f points" % max(dif))
from run_aviation import W as WA, S as SC, NAMES
H = NAMES.index("HEFA")
for y, AA in SC.items():
    e1 = dist_L(AA, WA, H); eB = {k: dist_B(AA, WA, k) for k in range(3) if k != H}
    print("   aviation", y, "margin %.4f, whole moves %.4f;" % (50 * lead(e1, eB, []), 50 * min(whole_margin(e1, d2) for d2 in eB.values())),
          "K: value, check, enumeration", [(K, round(50 * q["value"], 3), q["check"], round(50 * max(lead(e1, eB, T) for T in itertools.combinations(range(10), K)), 3)) for K in (1, 2, 3) for q in [best_verdict(e1, eB, K)]])

print("5. example: four experts, three offers; offer j scores 1 on criterion j and 0 on the others")
A = np.eye(3); W = np.array([[.50, .25, .25], [.55, .40, .05], [.55, .05, .40], [.90, .05, .05]]); e1 = dist_L(A, W, 0); eB = {k: dist_B(A, W, k) for k in (1, 2)}
print("   t", (50 * e1).round(2), "r(2)", (50 * eB[1]).round(2), "r(3)", (50 * eB[2]).round(2))
for T in ((), (0,), (1,), (2,), (3,)): print("   confirmed", ["ABCD"[s] for s in T], "margins", [round(50 * margin(e1, eB[k], T), 2) for k in (1, 2)], "verdict %.2f, whole moves %.2f" % (50 * lead(e1, eB, T), 50 * min(whole_margin(e1, eB[k], T) for k in (1, 2))))
q = best_verdict(e1, eB, 1); print("   best list", ["ABCD"[s] for s in q["S"]], "margin %.2f, bound %.2f, check" % (50 * q["value"], 50 * q["upper"]), q["check"])

print("6. infinite bound U(K)")
W = np.array([[1, 0, 0]] * 3 + [[0, 1, 0]] * 2 + [[0, 0, 1]] * 2, float); e1 = dist_L(A, W, 0); eB = {k: dist_B(A, W, k) for k in (1, 2)}; q = best_verdict(e1, eB, 5)
print("   seven experts, five calls: best margins against the single rivals", [float(best_callback(e1, eB[k], 5)[0]) for k in (1, 2)], "; verdict %.3f points, enumeration %.3f, 1/14 = %.3f" % (50 * q["value"], 50 * max(lead(e1, eB, T) for T in itertools.combinations(range(7), 5)), 100 / 14))
rng = np.random.default_rng(97); fin = inf = 0; worst = 0.0
for it in range(1500):
    m = int(rng.integers(3, 6)); nc = int(rng.integers(3, 5)); N = int(rng.integers(5, 10))
    if it % 3 == 0: A, W = np.eye(m), np.eye(m)[rng.integers(0, m, N)]
    else: A, W = random_panel(rng, m, nc, N, alpha=float(rng.choice([0.2, 0.5, 1.0])))
    b = shares(A, W); i = int(b.argmax())
    if (b == b[i]).sum() > 1: continue
    e1 = dist_L(A, W, i)
    if not np.isfinite(e1).all(): continue
    eB = {k: dist_B(A, W, k) for k in range(m) if k != i}
    for K in range(2, N):
        if np.isfinite(min(best_callback(e1, d2, K)[0] for d2 in eB.values())): continue
        br = max(lead(e1, eB, T) for T in itertools.combinations(range(N), K)); q = best_verdict(e1, eB, K, always_solve=True); q0 = best_verdict(e1, eB, K)
        if np.isinf(br): inf += 1; assert np.isinf(q["value"]) and np.isinf(q0["value"])
        else: fin += 1; worst = max(worst, abs(q["value"] - br), abs(q0["value"] - br))
print("   random panels: largest margin of the verdict finite in %d cases, infinite in %d; largest difference to the enumeration %.1e" % (fin, inf, worst))
