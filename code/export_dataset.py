# -*- coding: utf-8 -*-
"""Rebuild data/fronts_urban.csv and data/reference_point.json from results/raw_runs.json.

The archive is a plain flattening of the per-seed, per-algorithm solution records,
so it can be regenerated without re-running the optimiser.

Run from the package root:
    python code/export_dataset.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    raw_path = os.path.join(ROOT, "results", "raw_runs.json")
    raw = json.load(open(raw_path, encoding="utf8"))
    runs = raw["runs"]

    out = os.path.join(ROOT, "data", "fronts_urban.csv")
    n = 0
    with open(out, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "seed", "solution_id", "N_nodes", "duty_cycle", "P_tx_mW",
                    "maintenance_months", "energy_efficiency_bits_per_J",
                    "total_cost_usd_per_node_year", "S_E", "S_S", "S_G", "S_ESG", "feasible"])
        for alg, by_seed in runs.items():
            for seed in sorted(by_seed, key=lambda s: int(s)):
                for i, s in enumerate(by_seed[seed]):
                    w.writerow([alg, seed, i, s["N"], round(s["delta"], 6), round(s["Ptx"], 6), s["M"],
                                round(s["eta_E"], 3), round(s["C_tot"], 4),
                                round(s["S_E"], 6), round(s["S_S"], 6), round(s["S_G"], 6),
                                round(s["S_ESG"], 6), int(bool(s["feasible"]))])
                    n += 1

    flat = [s for a in runs for sd in runs[a].values() for s in sd]
    meta = {
        "ideal": [-max(s["eta_E"] for s in flat),
                  min(s["C_tot"] for s in flat),
                  -max(s["S_ESG"] for s in flat)],
        "reference_point": raw["reference"],
        "objective_order": ["f1 = -energy_efficiency", "f2 = total_cost", "f3 = -S_ESG"],
        "note": ("Ideal point (best observed per objective) and the global reference point used "
                 "for hypervolume. Same reference for every algorithm and seed."),
    }
    json.dump(meta, open(os.path.join(ROOT, "data", "reference_point.json"), "w",
                         encoding="utf8"), indent=2)
    print(f"wrote {out} ({n} rows) and data/reference_point.json")


if __name__ == "__main__":
    main()
