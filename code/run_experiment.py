# -*- coding: utf-8 -*-
"""
Main experiment runner.

Produces, from actual algorithm runs (no hardcoded results):
  - results_table5.csv       -- urban baseline comparison (mean +/- sd)
  - results_table7.csv       -- ablation study
  - results_stats.csv        -- Wilcoxon p, Holm-adjusted p, CI, effect size
  - results_scenarios.csv    -- cross-scenario knee characteristics
  - results_sensitivity.csv  -- nine-point weight simplex study
  - results_scalability.csv  -- evaluation-budget / runtime study
  - raw_runs.json            -- all 30 seeds x algorithms (for auditing)

Usage:
    python run_experiment.py --seeds 30 --pop 80 --gen 120
    python run_experiment.py --seeds 30 --pop 200 --gen 341   # full paper budget
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from model import SCENARIOS, evaluate, A
from nsga2 import esg_nsga2, repair
from baselines import ALGORITHMS
from metrics import (
    hypervolume, compute_reference, igd, spread, feasibility_rate,
    wilcoxon_holm, holm_correction, friedman_nemenyi, mean_ci, _obj_array,
)

HERE = Path(__file__).resolve().parent
# package layout: code/ sits next to results/, so write one level up
OUT = (HERE.parent if HERE.name == "code" else HERE) / "results"
OUT.mkdir(exist_ok=True)


def metrics_for(sols, ref, ref_front):
    if not sols:
        return dict(HV=0.0, IGD=np.inf, Spread=0.0, Feas=0.0, n=0)
    return dict(
        HV=hypervolume(sols, ref),
        IGD=igd(sols, ref_front),
        Spread=spread(sols),
        Feas=feasibility_rate(sols),
        n=len(sols),
    )


def summarise_runs(run_metrics):
    """run_metrics: list of dict per seed -> mean+/-sd for each metric."""
    out = {}
    for key in ("HV", "IGD", "Spread", "Feas"):
        vals = np.array([r[key] for r in run_metrics], float)
        m, ci = mean_ci(vals)
        out[key] = m
        out[key + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[key + "_ci_lo"] = ci[0]
        out[key + "_ci_hi"] = ci[1]
    return out


def write_csv(name, rows, header):
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--pop", type=int, default=80)
    ap.add_argument("--gen", type=int, default=120)
    args = ap.parse_args()
    print("Experiment: seeds=%d pop=%d gen=%d" % (args.seeds, args.pop, args.gen))

    t0 = time.time()
    scen = SCENARIOS["urban"]
    seeds = list(range(1, args.seeds + 1))

    # ---- run all algorithms on urban scenario ----------------------------
    raw = {}
    all_sols = []
    for alg_name, fn in ALGORITHMS.items():
        print(" running", alg_name, flush=True)
        raw[alg_name] = {}
        for s in seeds:
            sols, nev = fn(scen, seed=s, pop_size=args.pop, max_gen=args.gen)
            raw[alg_name][s] = dict(
                n=len(sols), evals=nev,
                solution_scores=[{k: r[k] for k in (
                    "eta_E", "C_tot", "S_E", "S_S", "S_G", "S_ESG",
                    "C_v", "A_v", "N", "delta", "Ptx", "M", "feasible")}
                    for r in sols],
            )
            all_sols.append(sols)

    ref_front_sols = []
    for sols in all_sols:
        ref_front_sols.extend(sols)
    fronts, _ = __import__("nsga2").non_dominated_sort(ref_front_sols)
    ref_front = [ref_front_sols[i] for i in fronts[0]] if fronts else ref_front_sols
    # Per manuscript: reference = nadir of union of NON-DOMINATED solutions,
    # inflated 10% in every objective.
    ref = compute_reference([ref_front])

    # ---- Table 5: baseline comparison ------------------------------------
    table5 = []
    per_seed_metrics = {}
    for alg_name in ALGORITHMS:
        rms = []
        for s in seeds:
            sols = [evaluate(np.array([r["N"], r["delta"], r["Ptx"], r["M"]]), scen)
                    for r in raw[alg_name][s]["solution_scores"]]
            rms.append(metrics_for(sols, ref, ref_front))
        per_seed_metrics[alg_name] = rms
        sm = summarise_runs(rms)
        evals = [raw[alg_name][s]["evals"] for s in seeds]
        table5.append([
            alg_name,
            "%.3f +/- %.3f" % (sm["HV"], sm["HV_sd"]),
            "%.3f +/- %.3f" % (sm["IGD"], sm["IGD_sd"]),
            "%.3f +/- %.3f" % (sm["Spread"], sm["Spread_sd"]),
            "%.1f" % (100.0 * sm["Feas"]),
            "%.0f" % float(np.mean(evals)),
            "%.0f" % float(np.mean([raw[alg_name][s]["n"] for s in seeds])),
        ])
    write_csv("results_table5.csv", table5,
              ["Method", "Hypervolume", "IGD", "Spread", "Feasibility (%)",
               "Function evaluations", "Returned solutions"])

    # ---- Statistics vs proposed ------------------------------------------
    prop = "Proposed ESG-NSGA-II"
    stats_rows = []
    pvals = {}
    for alg in ALGORITHMS:
        if alg == prop:
            continue
        a = [per_seed_metrics[prop][i]["HV"] for i in range(len(seeds))]
        b = [per_seed_metrics[alg][i]["HV"] for i in range(len(seeds))]
        r = wilcoxon_holm(a, b)
        pvals[alg] = r["p_value"]
        m, ci = mean_ci(np.array(a) - np.array(b))
        stats_rows.append([alg, r["statistic"], r["p_value"], "",
                           "%.4f" % m, "%.4f" % ci[0], "%.4f" % ci[1],
                           "%.4f" % r["effect_size"]])
    adj = holm_correction(pvals)
    for row in stats_rows:
        row[3] = adj[row[0]]
    write_csv("results_stats.csv", stats_rows,
              ["Comparison", "Wilcoxon W", "p", "p_Holm", "mean diff",
               "CI lower", "CI upper", "rank-biserial r"])

    fried = friedman_nemenyi({k: [m["HV"] for m in v] for k, v in per_seed_metrics.items()})
    (OUT / "results_friedman.json").write_text(
        json.dumps(dict(statistic=fried["statistic"], p_value=fried["p_value"],
                        mean_ranks=fried["mean_ranks"],
                        critical_difference=fried["critical_difference"]),
                   indent=2), encoding="utf-8")

    # ---- Ablation (Table 7) -----------------------------------------------
    def make_ablation(no_repair=False, no_adapt=False, no_crowd=False):
        def f(scen, seed, pop_size=80, max_gen=120, a=A):
            return esg_nsga2(scen, seed, pop_size=pop_size, max_gen=max_gen, a=a,
                             no_repair=no_repair, no_adapt=no_adapt,
                             no_crowd=no_crowd)
        return f
    ablation_runs = {
        "Complete proposed method": esg_nsga2,
        "Without ESG repair operator": make_ablation(no_repair=True),
        "Without adaptive parameter control": make_ablation(no_adapt=True),
        "Without crowding distance": make_ablation(no_crowd=True),
        "Without repair and adaptation": make_ablation(no_repair=True, no_adapt=True),
    }
    table7 = []
    for name, fn in ablation_runs.items():
        rms = []
        for s in seeds:
            sols, _ = fn(scen, seed=s, pop_size=args.pop, max_gen=args.gen)
            rms.append(metrics_for(sols, ref, ref_front))
        sm = summarise_runs(rms)
        table7.append([name,
                       "%.3f +/- %.3f" % (sm["HV"], sm["HV_sd"]),
                       "%.3f +/- %.3f" % (sm["IGD"], sm["IGD_sd"]),
                       "%.3f +/- %.3f" % (sm["Spread"], sm["Spread_sd"]),
                       "%.1f" % (100.0 * sm["Feas"])])
    write_csv("results_ablation.csv", table7,
              ["Variant", "Hypervolume", "IGD", "Spread", "Feasibility (%)"])

    # ---- Cross-scenario (Table 6) -----------------------------------------
    scenario_rows = []
    for sname, s in SCENARIOS.items():
        sols, nev = esg_nsga2(s, seed=1, pop_size=args.pop, max_gen=args.gen)
        if not sols:
            scenario_rows.append([sname, "no feasible solution"])
            continue
        best = max(sols, key=lambda r: r["eta_E"])
        worst = min(sols, key=lambda r: r["C_tot"])
        knee = max(sols, key=lambda r: r["S_ESG"])
        scenario_rows.append([
            sname,
            "%.0f" % best["eta_E"],
            "%.1f" % worst["C_tot"],
            "%.2f" % knee["S_E"], "%.2f" % knee["S_S"], "%.2f" % knee["S_G"],
            "%.2f" % knee["S_ESG"],
            "%.0f" % knee["eta_E"], "%.1f" % knee["C_tot"],
            "%.1f" % knee["Gamma"],
        ])
    write_csv("results_scenarios.csv", scenario_rows,
              ["Scenario", "Max efficiency (bits/J)", "Min cost ($/node/yr)",
               "Env at knee", "Social at knee", "Gov at knee", "Composite at knee",
               "Knee efficiency", "Knee cost", "Carbon at knee"])

    # ---- Sensitivity (nine-point simplex) ---------------------------------
    sens_rows = []
    wts = [(1/3, 1/3, 1/3), (0.40, 0.30, 0.30), (0.30, 0.40, 0.30),
           (0.30, 0.30, 0.40), (0.50, 0.25, 0.25), (0.25, 0.50, 0.25),
           (0.25, 0.25, 0.50), (0.20, 0.40, 0.40), (0.40, 0.20, 0.40)]
    for w in wts:
        # evaluate fixed representative configurations under each weight vector
        xs = [np.array([200, 0.6, 5, 12]), np.array([250, 0.8, 4, 9]),
              np.array([300, 0.9, 3, 6]), np.array([150, 0.5, 8, 15])]
        scores = []
        for x in xs:
            r = evaluate(x, scen, A, weights=w)
            scores.append(r["S_ESG"])
        sens_rows.append(["%.2f/%.2f/%.2f" % w] + ["%.3f" % v for v in scores])
    write_csv("results_sensitivity.csv", sens_rows,
              ["Weights E/S/G", "Config A", "Config B", "Config C", "Config D"])

    # ---- Scalability -------------------------------------------------------
    # Each budget is a REAL algorithm run with a generation cap chosen so that
    # the evaluation count stays near the budget. Network size scales the
    # deployment area (model.py), so coverage feasibility changes with N.
    scal_rows = []
    for N in [100, 200, 300, 400]:
        s = dict(scen); s["candidate_sites"] = N
        for budget in [10000, 50000, 68400]:
            # generations needed to reach ~budget with pop_size individuals
            max_gen = max(5, min(args.gen, int(budget / args.pop)))
            t = time.time()
            sols, nev = esg_nsga2(s, seed=7, pop_size=args.pop, max_gen=max_gen)
            wall = time.time() - t
            sc_ref = compute_reference([sols]) if sols else ref
            hv = hypervolume(sols, sc_ref) if sols else 0.0
            scal_rows.append([N, budget, "%.4f" % hv, nev,
                              "%.3f" % wall,
                              "%.6f" % (wall / nev if nev else 0.0)])
    write_csv("results_scalability.csv", scal_rows,
              ["Nodes", "Budget (evaluations)", "Hypervolume", "Actual evaluations",
               "Wall clock (s)", "Seconds per evaluation"])

    # ---- raw runs ----------------------------------------------------------
    with open(OUT / "raw_runs.json", "w", encoding="utf-8") as f:
        json.dump(dict(config=dict(seeds=args.seeds, pop=args.pop, gen=args.gen),
                       reference=ref.tolist(), runs=raw), f)

    print("Done in %.1f s" % (time.time() - t0))
    print("Results in", OUT)


if __name__ == "__main__":
    main()
