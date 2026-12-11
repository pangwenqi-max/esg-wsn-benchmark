# -*- coding: utf-8 -*-
"""
ESG-NSGA-II and baseline algorithms.

Implements the algorithm as described in the manuscript Sections 3.6 and
Table 3:
  - LHS initialisation
  - constrained domination (feasible dominates infeasible)
  - ESG repair operator: finite-difference sensitivity, step delta(duty)=0.02
    or delta(N)=+1, K_repair=10, rollback on service-constraint violation
  - adaptive probabilities pc = 0.70+0.25(1-D), pm = 0.01+0.19(1-f)
  - crowding distance, elitist preservation
  - final filter: released set restricted to verified feasible solutions
"""
import numpy as np
from model import evaluate, BOUNDS, Assumptions, A

LOW = np.array([BOUNDS["N"][0], BOUNDS["delta"][0], BOUNDS["Ptx_mW"][0], BOUNDS["M"][0]], float)
HIGH = np.array([BOUNDS["N"][1], BOUNDS["delta"][1], BOUNDS["Ptx_mW"][1], BOUNDS["M"][1]], float)


def lhs(n, rng):
    """Latin hypercube sampling in [0,1]^4."""
    d = 4
    out = np.empty((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm + rng.random(n)) / n
    return out


def decode(u):
    x = LOW + u * (HIGH - LOW)
    x[0] = np.round(x[0])   # node count integer
    x[3] = np.round(x[3])   # maintenance interval integer months
    return x


def dominates(a, b):
    """Constrained Pareto dominance: feasible beats infeasible."""
    fa = (a["f1"], a["f2"], a["f3"]); fb = (b["f1"], b["f2"], b["f3"])
    if a["feasible"] != b["feasible"]:
        return a["feasible"]
    le = all(p <= q for p, q in zip(fa, fb))
    lt = any(p < q for p, q in zip(fa, fb))
    return le and lt


def non_dominated_sort(pop):
    """Return list of fronts (lists of indices)."""
    n = len(pop); S = [[] for _ in range(n)]; nd = [0] * n; rank = [0] * n
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(pop[p], pop[q]):
                S[p].append(q)
            elif dominates(pop[q], pop[p]):
                nd[p] += 1
        if nd[p] == 0:
            rank[p] = 0
    fronts = [[]]
    for p in range(n):
        if nd[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                nd[q] -= 1
                if nd[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
        else:
            break
    return fronts, rank


class EvalCache:
    """Cache evaluations by rounded decision vector to save budget."""
    def __init__(self, scen, a=A):
        self.scen = scen; self.a = a; self.count = 0; self.d = {}

    def __call__(self, x):
        key = tuple(np.round(x, 4))
        if key not in self.d:
            self.d[key] = evaluate(x, self.scen, self.a)
            self.count += 1
        return self.d[key]


def repair(x, ev, scen, k_max=10):
    """ESG repair as in manuscript Section 3.6 / Eq. (20)."""
    x = x.copy()
    for _ in range(k_max):
        r = ev(x)
        if r["feasible"]:
            return x
        delta_v = r["violation"]
        # finite-difference sensitivity of S_ESG to duty cycle and node count
        eps = 0.02
        x1 = x.copy(); x1[1] = min(HIGH[1], x[1] + eps)
        x2 = x.copy(); x2[2] = min(HIGH[2], x[2] + eps)
        s_d = (ev(x1)["S_ESG"] - r["S_ESG"]) / eps
        s_p = (ev(x2)["S_ESG"] - r["S_ESG"]) / eps
        # rank by absolute sensitivity; prefer duty then node count per manuscript
        if abs(s_d) >= abs(s_p):
            cand = x.copy()
            cand[1] = min(HIGH[1], x[1] + 0.02) if s_d >= 0 else max(LOW[1], x[1] - 0.02)
        else:
            cand = x.copy()
            cand[0] = min(HIGH[0], x[0] + 1)
        rc = ev(cand)
        if rc["violation"] < delta_v and rc["feas_cov"] and rc["feas_av"]:
            x = cand
        else:
            break
    return x


def crowding(front, results):
    """Crowding distance for one front (list of indices)."""
    n = len(front)
    cd = np.zeros(n)
    if n <= 2:
        return cd
    for k in range(3):
        vals = np.array([results[i]["f%d" % (k + 1)] for i in front])
        order = np.argsort(vals)
        cd[order[0]] = np.inf; cd[order[-1]] = np.inf
        span = vals[order[-1]] - vals[order[0]]
        if span <= 0:
            continue
        for t in range(1, n - 1):
            cd[order[t]] += (vals[order[t + 1]] - vals[order[t - 1]]) / span
    return cd


def sbx(parent1, parent2, rng, eta=15):
    c1 = parent1.copy(); c2 = parent2.copy()
    for j in range(4):
        if rng.random() < 0.5:
            lo, hi = LOW[j], HIGH[j]
            if hi <= lo:
                continue
            x1, x2 = parent1[j], parent2[j]
            if abs(x1 - x2) > 1e-12:
                if x1 > x2:
                    x1, x2 = x2, x1
                r = rng.random()
                beta = 1.0 + 2.0 * (x1 - lo) / (x2 - x1)
                alpha = 2.0 - beta ** (-(eta + 1.0)) * r
                gamma = (1.0 / alpha) ** (1.0 / (eta + 1.0))
                c1[j] = 0.5 * ((x1 + x2) - gamma * (x2 - x1))
                c2[j] = 0.5 * ((x1 + x2) + gamma * (x2 - x1))
        c1[j] = np.clip(c1[j], LOW[j], HIGH[j])
        c2[j] = np.clip(c2[j], LOW[j], HIGH[j])
    c1[0] = np.round(c1[0]); c2[0] = np.round(c2[0])
    c1[3] = np.round(c1[3]); c2[3] = np.round(c2[3])
    return c1, c2


def mutate(x, rng, pm):
    y = x.copy()
    for j in range(4):
        if rng.random() < pm:
            y[j] = rng.uniform(LOW[j], HIGH[j])
    y[0] = np.round(y[0]); y[3] = np.round(y[3])
    return y


def esg_nsga2(scen, seed, pop_size=200, max_gen=341, a=A, verbose=False,
              no_repair=False, no_adapt=False, no_crowd=False):
    """Run ESG-NSGA-II. Returns (released feasible solutions, evaluation count)."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    U = lhs(pop_size, rng)
    X = np.array([decode(u) for u in U])
    # repair initial infeasible individuals
    X = np.array([repair(x, ev, scen) if not ev(x)["feasible"] else x for x in X])
    R = [ev(x) for x in X]
    gen = 0
    while gen < max_gen and ev.count < 68400:
        fronts, rank = non_dominated_sort(R)
        # diversity D = mean crowding distance normalised to [0,1]
        # Precompute crowding per original index (avoids O(n) recompute in select)
        cd_by_index = np.zeros(pop_size)
        cds = []
        for f in fronts:
            fc = crowding(f, R)
            for idx, val in zip(f, fc):
                cd_by_index[idx] = val
                cds.append(val)
        cds = np.nan_to_num(np.array(cds), nan=0.0, posinf=1.0)
        cd_by_index = np.nan_to_num(cd_by_index, nan=0.0, posinf=1.0)
        D = float(np.clip(np.mean(cds), 0.0, 1.0))
        f_rate = float(np.mean([r["feasible"] for r in R]))
        if no_adapt:
            pc, pm = 0.90, 0.10   # fixed probabilities (ablation)
        else:
            pc = float(np.clip(0.70 + 0.25 * (1.0 - D), 0.70, 0.95))
            pm = float(np.clip(0.01 + 0.19 * (1.0 - f_rate), 0.01, 0.20))

        # binary tournament selection
        def select():
            i, j = rng.integers(0, pop_size, 2)
            if rank[i] < rank[j]:
                return X[i]
            if rank[i] > rank[j]:
                return X[j]
            if no_crowd:
                return X[i] if rng.random() < 0.5 else X[j]
            return X[i] if cd_by_index[i] >= cd_by_index[j] else X[j]

        offspring = []
        while len(offspring) < pop_size:
            p1, p2 = select(), select()
            if rng.random() < pc:
                c1, c2 = sbx(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            c1 = mutate(c1, rng, pm); c2 = mutate(c2, rng, pm)
            for c in (c1, c2):
                if not no_repair and not ev(c)["feasible"]:
                    c = repair(c, ev, scen)
                offspring.append(c)
                if len(offspring) >= pop_size:
                    break
        offspring = np.array(offspring)
        # elitist merge: (mu+lambda) selection by rank then crowding
        Xall = np.vstack([X, offspring])
        Rall = [ev(x) for x in Xall]
        fronts_all, rank_all = non_dominated_sort(Rall)
        newX, newR = [], []
        for f in fronts_all:
            if len(newX) + len(f) <= pop_size:
                for i in f:
                    newX.append(Xall[i]); newR.append(Rall[i])
            else:
                cd = crowding(f, Rall)
                order = np.argsort(-cd)[:pop_size - len(newX)]
                for i in order:
                    newX.append(Xall[f[i]]); newR.append(Rall[f[i]])
                break
        X = np.array(newX); R = newR
        gen += 1
        if verbose and gen % 50 == 0:
            print("  gen %d evals %d feasible %.2f" % (gen, ev.count, np.mean([r["feasible"] for r in R])))

    # final filter: released set restricted to verified feasible
    released = [r for r in R if r["feasible"]]
    return released, ev.count


if __name__ == "__main__":
    from model import SCENARIOS
    s = SCENARIOS["urban"]
    sols, nev = esg_nsga2(s, seed=1, pop_size=40, max_gen=10)
    print("test: solutions=%d evals=%d hv sample=%.3f" %
          (len(sols), nev, max(r["S_ESG"] for r in sols) if sols else -1))
