# -*- coding: utf-8 -*-
"""
Baseline algorithms from the manuscript Section 4.1.2.

Five classical baselines:
  1. Energy-only GA       -- maximises energy efficiency only
  2. Cost-only GA         -- minimises cost only
  3. Weighted-sum GA      -- scalarised three objectives
  4. Standard NSGA-II     -- no ESG repair, no adaptive probabilities
  5. Random search        -- filters non-dominated feasible configurations

Three advanced CMOP comparators:
  6. epsilon-constrained NSGA-II  -- adaptive epsilon level
  7. C-TAEA                       -- cooperative archives (feasible/infeasible)
  8. PPS (push-and-pull search)   -- two-stage constrained search

All use the same population (200), budget (68,400 evaluations) and encoding.
"""
import numpy as np
from model import evaluate, BOUNDS, A
from nsga2 import (
    LOW, HIGH, lhs, decode, dominates, non_dominated_sort, crowding,
    sbx, mutate, EvalCache, esg_nsga2,
)


def _simple_ga(scen, seed, mode, pop_size=200, max_gen=341, a=A):
    """Single-objective / weighted-sum GA sharing the NSGA-II operators."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    X = np.array([decode(u) for u in lhs(pop_size, rng)])
    R = [ev(x) for x in X]
    for _ in range(max_gen):
        fronts, rank = non_dominated_sort(R)
        def sel():
            i, j = rng.integers(0, pop_size, 2)
            return X[i] if rank[i] <= rank[j] else X[j]
        off = []
        while len(off) < pop_size:
            p1, p2 = sel(), sel()
            c1, c2 = sbx(p1, p2, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
            for c in (c1, c2):
                off.append(mutate(c, rng, 0.1))
                if len(off) >= pop_size:
                    break
        off = np.array(off)
        # scalar fitness
        def fit(r):
            if mode == "energy":
                return -r["eta_E"]
            if mode == "cost":
                return r["C_tot"]
            # weighted sum: normalised
            return -r["eta_E"] / 1e6 + r["C_tot"] / 300.0 - r["S_ESG"]
        Xall = np.vstack([X, off]); Rall = [ev(x) for x in Xall]
        idx = np.argsort([fit(r) for r in Rall])[:pop_size]
        X = Xall[idx]; R = [Rall[i] for i in idx]
        if ev.count >= 68400:
            break
    feasible = [r for r in R if r["feasible"]]
    return feasible, ev.count


def energy_only_ga(scen, seed, **kw):
    return _simple_ga(scen, seed, "energy", **kw)


def cost_only_ga(scen, seed, **kw):
    return _simple_ga(scen, seed, "cost", **kw)


def weighted_sum_ga(scen, seed, **kw):
    return _simple_ga(scen, seed, "ws", **kw)


def random_search(scen, seed, pop_size=200, max_gen=341, a=A):
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    best = []
    for _ in range(max_gen):
        for _ in range(pop_size):
            x = decode(rng.random(4))
            r = ev(x)
            if r["feasible"]:
                best.append(r)
            if ev.count >= 68400:
                break
        if ev.count >= 68400:
            break
    # filter to non-dominated
    if not best:
        return [], ev.count
    fronts, _ = non_dominated_sort(best)
    return [best[i] for i in fronts[0]] if fronts else [], ev.count


def standard_nsga2(scen, seed, pop_size=200, max_gen=341, a=A):
    """Plain NSGA-II: no repair, no adaptive control, constrained domination off."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    X = np.array([decode(u) for u in lhs(pop_size, rng)])
    R = [ev(x) for x in X]
    for _ in range(max_gen):
        fronts, rank = non_dominated_sort(R)
        cd_by_index = np.zeros(pop_size)
        for f in fronts:
            for idx, val in zip(f, crowding(f, R)):
                cd_by_index[idx] = val
        def sel():
            i, j = rng.integers(0, pop_size, 2)
            if rank[i] != rank[j]:
                return X[i] if rank[i] < rank[j] else X[j]
            return X[i] if cd_by_index[i] >= cd_by_index[j] else X[j]
        off = []
        while len(off) < pop_size:
            p1, p2 = sel(), sel()
            c1, c2 = sbx(p1, p2, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
            for c in (c1, c2):
                off.append(mutate(c, rng, 0.1))
                if len(off) >= pop_size:
                    break
        Xall = np.vstack([X, np.array(off)])
        Rall = [ev(x) for x in Xall]
        fronts_all, _ = non_dominated_sort(Rall)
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
        if ev.count >= 68400:
            break
    feasible = [r for r in R if r["feasible"]]
    return feasible, ev.count


def epsilon_constrained_nsga2(scen, seed, pop_size=200, max_gen=341, a=A):
    """epsilon-constrained NSGA-II with adaptive epsilon level."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    X = np.array([decode(u) for u in lhs(pop_size, rng)])
    eps = scen["s_min"] * 0.95

    def eps_dom(p, q):
        vp = p["violation"]; vq = q["violation"]
        if vp <= eps and vq > eps:
            return True
        if vp > eps and vq <= eps:
            return False
        if abs(vp - vq) > 1e-9:
            return vp < vq
        return dominates(p, q)

    def sort_eps(R):
        n = len(R); S = [[] for _ in range(n)]; nd = [0] * n
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                if eps_dom(R[p], R[q]):
                    S[p].append(q)
                elif eps_dom(R[q], R[p]):
                    nd[p] += 1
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
                        nxt.append(q)
            i += 1
            if nxt:
                fronts.append(nxt)
            else:
                break
        return fronts

    R = [ev(x) for x in X]
    for gen in range(max_gen):
        fronts = sort_eps(R)
        rank = {}
        for k, f in enumerate(fronts):
            for i in f:
                rank[i] = k
        def sel():
            i, j = rng.integers(0, pop_size, 2)
            return X[i] if rank.get(i, 99) <= rank.get(j, 99) else X[j]
        off = []
        while len(off) < pop_size:
            p1, p2 = sel(), sel()
            c1, c2 = sbx(p1, p2, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
            for c in (c1, c2):
                off.append(mutate(c, rng, 0.1))
                if len(off) >= pop_size:
                    break
        Xall = np.vstack([X, np.array(off)])
        Rall = [ev(x) for x in Xall]
        fronts_all = sort_eps(Rall)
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
        # adaptive epsilon: decay toward zero
        eps = max(0.0, eps * 0.99)
        if ev.count >= 68400:
            break
    feasible = [r for r in R if r["feasible"]]
    return feasible, ev.count


def c_taea(scen, seed, pop_size=100, max_gen=341, a=A):
    """C-TAEA: cooperative archives for feasible and infeasible solutions."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    # two cooperating populations of pop_size/2
    half = pop_size // 2
    Xf = np.array([decode(u) for u in lhs(half, rng)])
    Xi = np.array([decode(u) for u in lhs(half, rng)])
    Rf = [ev(x) for x in Xf]; Ri = [ev(x) for x in Xi]
    for gen in range(max_gen):
        for X, R, target in ((Xf, Rf, True), (Xi, Ri, False)):
            fronts, rank = non_dominated_sort(R)
            def sel():
                i, j = rng.integers(0, half, 2)
                return X[i] if rank[i] <= rank[j] else X[j]
            off = []
            while len(off) < half:
                p1, p2 = sel(), sel()
                c1, c2 = sbx(p1, p2, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
                for c in (c1, c2):
                    off.append(mutate(c, rng, 0.1))
                    if len(off) >= half:
                        break
            Xall = np.vstack([X, np.array(off)])
            Rall = [ev(x) for x in Xall]
            fronts_all, _ = non_dominated_sort(Rall)
            newX, newR = [], []
            for f in fronts_all:
                if len(newX) + len(f) <= half:
                    for i in f:
                        newX.append(Xall[i]); newR.append(Rall[i])
                else:
                    cd = crowding(f, Rall)
                    order = np.argsort(-cd)[:half - len(newX)]
                    for i in order:
                        newX.append(Xall[f[i]]); newR.append(Rall[f[i]])
                    break
            if target:
                Xf, Rf = np.array(newX), newR
            else:
                Xi, Ri = np.array(newX), newR
        # cooperation: migrate best infeasible with low violation into feasible archive
        if Ri:
            k = int(np.argmin([r["violation"] for r in Ri]))
            if Ri[k]["violation"] < 0.05:
                Xf = np.vstack([Xf[:-1], Xi[k]])
                Rf = Rf[:-1] + [Ri[k]]
        if ev.count >= 68400:
            break
    feasible = [r for r in Rf if r["feasible"]]
    return feasible, ev.count


def pps(scen, seed, pop_size=200, max_gen=341, a=A):
    """Push-and-pull search: stage 1 ignores constraint, stage 2 enforces it."""
    rng = np.random.default_rng(seed)
    ev = EvalCache(scen, a)
    X = np.array([decode(u) for u in lhs(pop_size, rng)])
    R = [ev(x) for x in X]
    stage1 = max_gen // 2
    for gen in range(max_gen):
        if gen == stage1:
            # pull stage: repair infeasible individuals
            from nsga2 import repair
            X = np.array([repair(x, ev, scen) if not ev(x)["feasible"] else x for x in X])
            R = [ev(x) for x in X]
        fronts, rank = non_dominated_sort(R)
        def sel():
            i, j = rng.integers(0, pop_size, 2)
            return X[i] if rank[i] <= rank[j] else X[j]
        off = []
        while len(off) < pop_size:
            p1, p2 = sel(), sel()
            c1, c2 = sbx(p1, p2, rng) if rng.random() < 0.9 else (p1.copy(), p2.copy())
            for c in (c1, c2):
                off.append(mutate(c, rng, 0.1))
                if len(off) >= pop_size:
                    break
        Xall = np.vstack([X, np.array(off)])
        Rall = [ev(x) for x in Xall]
        fronts_all, _ = non_dominated_sort(Rall)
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
        if ev.count >= 68400:
            break
    feasible = [r for r in R if r["feasible"]]
    return feasible, ev.count


ALGORITHMS = {
    "Proposed ESG-NSGA-II": esg_nsga2,
    "Standard NSGA-II": standard_nsga2,
    "Weighted-sum GA": weighted_sum_ga,
    "Energy-only GA": energy_only_ga,
    "Cost-only GA": cost_only_ga,
    "Random search": random_search,
    "epsilon-constrained NSGA-II": epsilon_constrained_nsga2,
    "C-TAEA": c_taea,
    "Push and pull search (PPS)": pps,
}


if __name__ == "__main__":
    from model import SCENARIOS
    s = SCENARIOS["urban"]
    for name, fn in ALGORITHMS.items():
        sols, nev = fn(s, seed=1, pop_size=30, max_gen=5)
        print("%-30s solutions=%3d evals=%5d" % (name, len(sols), nev))
