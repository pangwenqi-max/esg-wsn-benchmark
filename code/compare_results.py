# -*- coding: utf-8 -*-
"""Compare freshly regenerated result tables with the deposited ones.

Usage (after `python code/run_parallel.py --seeds 30 --pop 80 --gen 120`):
    python code/compare_results.py [--rtol 1e-9]

`results/*.csv` and `results/results_friedman.json` are the files the runner has
just overwritten; `results/expected/` holds the copies deposited with the paper.
Every cell is compared as a number when both sides parse as numbers, otherwise as
a stripped string. Values written as "mean +/- sd" are split and compared term by
term, so a difference in the third decimal is reported as a failure.
"""
import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def tokens(cell):
    """Return the list of numbers in a cell, or None if the cell is not numeric."""
    found = NUM.findall(cell.replace(",", ""))
    if not found:
        return None
    rest = NUM.sub("", cell.replace(",", "")).strip()
    if rest and set(rest) - set("+-/ "):
        return None
    return [float(x) for x in found]


def compare_file(path_new, path_ref, rtol):
    with open(path_new, encoding="utf-8-sig", newline="") as fh:
        new = list(csv.reader(fh))
    with open(path_ref, encoding="utf-8-sig", newline="") as fh:
        ref = list(csv.reader(fh))
    if len(new) != len(ref):
        return [f"row count {len(new)} != {len(ref)}"], 0
    diffs, checked = [], 0
    for r, (rn, rr) in enumerate(zip(new, ref), 1):
        if len(rn) != len(rr):
            diffs.append(f"row {r}: column count {len(rn)} != {len(rr)}")
            continue
        for c, (cn, cr) in enumerate(zip(rn, rr), 1):
            cn, cr = cn.strip(), cr.strip()
            if cn == cr:
                checked += 1
                continue
            tn, tr = tokens(cn), tokens(cr)
            if tn is not None and tr is not None and len(tn) == len(tr):
                checked += 1
                for a, b in zip(tn, tr):
                    if abs(a - b) > rtol * max(1.0, abs(b)):
                        diffs.append(f"row {r} col {c}: {cn!r} vs {cr!r}")
                        break
            else:
                diffs.append(f"row {r} col {c}: {cn!r} vs {cr!r}")
    return diffs, checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtol", type=float, default=1e-9)
    args = ap.parse_args()

    ref_dir = os.path.join(ROOT, "results", "expected")
    names = sorted(f for f in os.listdir(ref_dir) if f.endswith(".csv"))
    total_fail = total_checked = 0
    for name in names:
        p_new = os.path.join(ROOT, "results", name)
        if not os.path.exists(p_new):
            print(f"MISSING  {name}  (run code/run_parallel.py first)")
            total_fail += 1
            continue
        diffs, checked = compare_file(p_new, os.path.join(ref_dir, name), args.rtol)
        total_checked += checked
        status = "PASS" if not diffs else "FAIL"
        print(f"{status}  {name}  ({checked} cells)")
        for d in diffs[:10]:
            print("        " + d)
        total_fail += len(diffs)

    # Friedman block
    fr_new = os.path.join(ROOT, "results", "results_friedman.json")
    fr_ref = os.path.join(ref_dir, "results_friedman.json")
    if os.path.exists(fr_new):
        a = json.load(open(fr_new, encoding="utf8"))
        b = json.load(open(fr_ref, encoding="utf8"))
        bad = [k for k in b if k != "mean_ranks" and abs(float(a.get(k, 0)) - float(b[k]))
               > args.rtol * max(1.0, abs(float(b[k])))]
        print(("PASS" if not bad else "FAIL") + "  results_friedman.json"
              + ("" if not bad else f"  ({bad})"))
        total_fail += len(bad)
    else:
        print("MISSING  results_friedman.json")
        total_fail += 1

    print(f"\n{total_checked} numeric cells compared, {total_fail} mismatches")
    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()
