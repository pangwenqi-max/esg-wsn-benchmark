# -*- coding: utf-8 -*-
"""
Parallel experiment runner (Windows-safe, spawn-friendly).

Same outputs as run_experiment.py, but the (algorithm x seed) runs are
distributed over a process pool. All numbers are computed from actual runs.

Usage:
    python run_parallel.py --seeds 30 --pop 100 --gen 200 --workers 12
"""
import argparse
import csv
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from model import SCENARIOS, evaluate, A
from nsga2 import esg_nsga2
from baselines import ALGORITHMS
from metrics import (
    hypervolume, compute_reference, igd, spread, feasibility_rate,
    wilcoxon_holm, holm_correction, friedman_nemenyi, mean_ci,
)

HERE = Path(__file__).resolve().parent
# package layout: code/ sits next to results/, so write one level up
OUT = (HERE.parent if HERE.name == "code" else HERE) / "results"
OUT.mkdir(exist_ok=True)

ALGS = list(ALGORITHMS.keys())
PROP = "Proposed ESG-NSGA-II"

ABLATIONS = [
    ("Complete proposed method", {}),
    ("Without ESG repair operator", dict(no_repair=True)),
    ("Without adaptive parameter control", dict(no_adapt=True)),
    ("Without crowding distance", dict(no_crowd=True)),
    ("Without repair and adaptation", dict(no_repair=True, no_adapt=True)),
]

SCORE_KEYS = ("eta_E", "C_tot", "S_E", "S_S", "S_G", "S_ESG",
              "C_v", "A_v", "N", "delta", "Ptx", "M", "feasible")


def _worker(task):
    """Top-level worker so it is picklable under Windows spawn."""
    kind, name, seed, pop, gen, flags, node_override, scen_name = task
    from model import SCENARIOS as SC, evaluate as ev
    from nsga2 import esg_nsga2 as _esg
    from baselines import ALGORITHMS as AL

    if scen_name is not None and scen_name != "urban":
        scen = SC[scen_name]
    else:
        scen = dict(SC["urban"])
        if node_override is not None:
            scen["candidate_sites"] = node_override

    if kind == "alg":
        sols, nev = AL[name](scen, seed=seed, pop_size=pop, max_gen=gen)
    elif kind == "abl":
        sols, nev = _esg(scen, seed=seed, pop_size=pop, max_gen=gen, **flags)
    elif kind == "scal":
        sols, nev = _esg(scen, seed=7, pop_size=pop, max_gen=gen)
    elif kind == "scen":
        sols, nev = _esg(scen, seed=1, pop_size=pop, max_gen=gen)
    else:
        raise ValueError(kind)

    scores = [{k: (bool(r[k]) if k == "feasible" else float(r[k]))
               for k in SCORE_KEYS} for r in sols]
    return (kind, name, seed, node_override, scen_name, scores, nev)


def write_csv(name, rows, header):
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path.name, flush=True)


def rehydrate(scores, scen):
    return [evaluate(np.array([r["N"], r["delta"], r["Ptx"], r["M"]]), scen)
            for r in scores]


def metrics_for(sols, ref, ref_front, ideal):
    if not sols:
        return dict(HV=0.0, IGD=np.inf, Spread=0.0, Feas=0.0, n=0)
    return dict(
        HV=hypervolume(sols, ref, ideal),
        IGD=igd(sols, ref_front),
        Spread=spread(sols),
        Feas=feasibility_rate(sols),
        n=len(sols),
    )


def ms(sm, key):
    """Format mean +/- sd, or n/a when the metric is undefined."""
    v, d = sm[key], sm[key + "_sd"]
    if not (np.isfinite(v) and np.isfinite(d)):
        return "n/a"
    return "%.3f +/- %.3f" % (v, d)


def summarise(rms):
    out = {}
    for key in ("HV", "IGD", "Spread", "Feas"):
        vals = np.array([r[key] for r in rms], float)
        m, ci = mean_ci(vals)
        out[key] = m
        out[key + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[key + "_ci_lo"] = ci[0]
        out[key + "_ci_hi"] = ci[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-runs", action="store_true",
                    help="reuse cached raw task results, skip algorithm runs")
    args = ap.parse_args()
    print("Parallel experiment: seeds=%d pop=%d gen=%d workers=%d"
          % (args.seeds, args.pop, args.gen, args.workers), flush=True)

    t0 = time.time()
    scen = SCENARIOS["urban"]
    seeds = list(range(1, args.seeds + 1))

    tasks = []
    for alg in ALGS:
        for s in seeds:
            tasks.append(("alg", alg, s, args.pop, args.gen, {}, None, None))
    for name, flags in ABLATIONS:
        for s in seeds:
            tasks.append(("abl", name, s, args.pop, args.gen, flags, None, None))
    for N in [100, 200, 300, 400]:
        for budget in [10000, 50000, 68400]:
            max_gen = max(5, int(budget / args.pop))
            tasks.append(("scal", "%d/%d" % (N, budget), 7, args.pop,
                          max_gen, {}, N, None))
    for sname in SCENARIOS:
        tasks.append(("scen", sname, 1, args.pop, args.gen, {}, None, sname))

    cache = OUT / "_runs_cache.pkl"
    print("total tasks:", len(tasks), flush=True)
    if args.skip_runs and cache.exists():
        with open(cache, "rb") as f:
            results = pickle.load(f)
        print("loaded %d cached task results" % len(results), flush=True)
    else:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(_worker, tasks, chunksize=1))
        except (BrokenProcessPool, OSError) as exc:
            # Restricted containers sometimes forbid spawning worker processes.
            # The workload is embarrassingly parallel, so fall back to a serial
            # sweep instead of failing the replication.
            print("process pool unavailable (%s); running serially" % exc, flush=True)
            results = [_worker(t) for t in tasks]
        # Persist immediately: post-processing can then be re-run cheaply.
        with open(cache, "wb") as f:
            pickle.dump(results, f)
        print("cached %d task results" % len(results), flush=True)
    print("runs finished in %.1f s" % (time.time() - t0), flush=True)

    # ---- organise ----------------------------------------------------------
    raw = {a: {} for a in ALGS}
    abl = {n: {} for n, _ in ABLATIONS}
    scal = {}
    scen_res = {}
    all_sols = []
    for kind, name, seed, node, sname, scores, nev in results:
        if kind == "alg":
            raw[name][seed] = scores
            all_sols.append(rehydrate(scores, scen))
        elif kind == "abl":
            abl[name][seed] = scores
            all_sols.append(rehydrate(scores, scen))
        elif kind == "scal":
            scal[name] = (node, scores, nev)
        elif kind == "scen":
            sc = SCENARIOS[sname]
            scen_res[sname] = rehydrate(scores, sc)

    # Keep the O(n^2) non-dominated sort small: filter locally per run first,
    # cap the candidate pool, then do one global pass.  The reference point is
    # computed vectorised over ALL observed solutions (O(n), no sorting).
    from nsga2 import non_dominated_sort as nds
    cand = []
    for sols in all_sols:
        if not sols:
            continue
        fr, _ = nds(sols)                     # <= pop_size points, cheap
        cand.extend([sols[i] for i in fr[0]][:20])
    rng = np.random.default_rng(0)
    if len(cand) > 1500:
        cand = [cand[i] for i in rng.choice(len(cand), 1500, replace=False)]
    fr, _ = nds(cand)
    ref_front = [cand[i] for i in fr[0]] if fr else cand
    all_flat = [r for sols in all_sols for r in sols]
    ref = compute_reference([all_flat]) if all_flat else np.ones(3)
    g_ideal = (np.array([[r["f1"], r["f2"], r["f3"]] for r in all_flat]).min(axis=0)
               if all_flat else np.zeros(3))
    print("reference point:", ref.tolist(), "| global ideal:", g_ideal.tolist(),
          "| ref front points:", len(ref_front), flush=True)

    # ---- Table 5 -----------------------------------------------------------
    per_seed = {}
    table5 = []
    for alg in ALGS:
        rms = [metrics_for(rehydrate(raw[alg][s], scen), ref, ref_front, g_ideal)
               for s in seeds]
        per_seed[alg] = rms
        sm = summarise(rms)
        evals = [len(raw[alg][s]) for s in seeds]
        table5.append([alg,
                       ms(sm, "HV"),
                       ms(sm, "IGD"),
                       ms(sm, "Spread"),
                       "%.1f +/- %.1f" % (100 * sm["Feas"], 100 * sm["Feas_sd"]),
                       "%.4f" % sm["HV_ci_lo"], "%.4f" % sm["HV_ci_hi"],
                       "%.0f" % float(np.mean(evals))])
    write_csv("results_table5.csv", table5,
              ["Method", "Hypervolume", "IGD", "Spread", "Feasibility (%)",
               "HV CI lower", "HV CI upper", "Returned solutions"])

    # ---- Statistics --------------------------------------------------------
    stats_rows, pvals = [], {}
    for alg in ALGS:
        if alg == PROP:
            continue
        a = [per_seed[PROP][i]["HV"] for i in range(len(seeds))]
        b = [per_seed[alg][i]["HV"] for i in range(len(seeds))]
        r = wilcoxon_holm(a, b)
        pvals[alg] = r["p_value"]
        m, ci = mean_ci(np.array(a) - np.array(b))
        stats_rows.append([alg, r["statistic"], "%.6g" % r["p_value"], "",
                           "%.4f" % m, "%.4f" % ci[0], "%.4f" % ci[1],
                           "%.4f" % r["effect_size"]])
    adj = holm_correction(pvals)
    for row in stats_rows:
        row[3] = "%.6g" % adj[row[0]]
    write_csv("results_stats.csv", stats_rows,
              ["Comparison", "Wilcoxon W", "p", "p_Holm", "mean HV diff",
               "CI lower", "CI upper", "rank-biserial r"])

    fried = friedman_nemenyi({k: [m["HV"] for m in v] for k, v in per_seed.items()})
    (OUT / "results_friedman.json").write_text(
        json.dumps(dict(statistic=fried["statistic"], p_value=fried["p_value"],
                        mean_ranks=fried["mean_ranks"],
                        critical_difference=fried["critical_difference"]),
                   indent=2), encoding="utf-8")
    print("wrote results_friedman.json", flush=True)

    # ---- Ablation (Table 7) ------------------------------------------------
    table7 = []
    for name, _ in ABLATIONS:
        rms = [metrics_for(rehydrate(abl[name][s], scen), ref, ref_front, g_ideal)
               for s in seeds]
        sm = summarise(rms)
        table7.append([name,
                       ms(sm, "HV"),
                       ms(sm, "IGD"),
                       ms(sm, "Spread"),
                       "%.1f +/- %.1f" % (100 * sm["Feas"], 100 * sm["Feas_sd"])])
    write_csv("results_ablation.csv", table7,
              ["Variant", "Hypervolume", "IGD", "Spread", "Feasibility (%)"])

    # ---- Cross-scenario (Table 6) -----------------------------------------
    sc_rows = []
    for sname, sols in scen_res.items():
        if not sols:
            sc_rows.append([sname, "no feasible solution"])
            continue
        best = max(sols, key=lambda r: r["eta_E"])
        worst = min(sols, key=lambda r: r["C_tot"])
        knee = max(sols, key=lambda r: r["S_ESG"])
        sc_rows.append([sname, "%.0f" % best["eta_E"], "%.1f" % worst["C_tot"],
                        "%.2f" % knee["S_E"], "%.2f" % knee["S_S"],
                        "%.2f" % knee["S_G"], "%.2f" % knee["S_ESG"],
                        "%.0f" % knee["eta_E"], "%.1f" % knee["C_tot"],
                        "%.1f" % knee["Gamma"]])
    write_csv("results_scenarios.csv", sc_rows,
              ["Scenario", "Max efficiency (bits/J)", "Min cost ($/node/yr)",
               "Env at knee", "Social at knee", "Gov at knee", "Composite at knee",
               "Knee efficiency", "Knee cost", "Carbon at knee"])

    # ---- Sensitivity (nine-point simplex) ---------------------------------
    wts = [(1/3, 1/3, 1/3), (0.40, 0.30, 0.30), (0.30, 0.40, 0.30),
           (0.30, 0.30, 0.40), (0.50, 0.25, 0.25), (0.25, 0.50, 0.25),
           (0.25, 0.25, 0.50), (0.20, 0.40, 0.40), (0.40, 0.20, 0.40)]
    xs = [np.array([200, 0.6, 5, 12]), np.array([250, 0.8, 4, 9]),
          np.array([300, 0.9, 3, 6]), np.array([150, 0.5, 8, 15])]
    sens_rows = []
    for w in wts:
        vals = [evaluate(x, scen, A, weights=w)["S_ESG"] for x in xs]
        sens_rows.append(["%.2f/%.2f/%.2f" % w] + ["%.3f" % v for v in vals])
    write_csv("results_sensitivity.csv", sens_rows,
              ["Weights E/S/G", "Config A", "Config B", "Config C", "Config D"])

    # ---- Scalability -------------------------------------------------------
    scal_rows = []
    for key, (node, scores, nev) in scal.items():
        N, budget = key.split("/")
        s = dict(scen); s["candidate_sites"] = node
        sols = rehydrate(scores, s)
        sc_ref = compute_reference([sols]) if sols else ref
        hv = hypervolume(sols, sc_ref, g_ideal) if sols else 0.0
        scal_rows.append([N, budget, "%.4f" % hv, nev, "%.1f" % (100 * feasibility_rate(sols))])
    write_csv("results_scalability.csv", scal_rows,
              ["Nodes", "Budget (evaluations)", "Hypervolume",
               "Actual evaluations", "Feasibility (%)"])

    # ---- raw runs ----------------------------------------------------------
    with open(OUT / "raw_runs.json", "w", encoding="utf-8") as f:
        json.dump(dict(config=dict(seeds=args.seeds, pop=args.pop, gen=args.gen,
                                   workers=args.workers),
                       reference=ref.tolist(),
                       table5=table5, ablation=table7, stats=stats_rows,
                       runs={a: {str(s): v for s, v in d.items()}
                             for a, d in raw.items()}), f)
    print("wrote raw_runs.json", flush=True)
    print("Done in %.1f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
