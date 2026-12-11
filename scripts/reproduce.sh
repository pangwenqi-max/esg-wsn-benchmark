#!/usr/bin/env bash
# Full replication of the reported tables. Runtime ~10 min on 12 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -r requirements.txt
python code/run_parallel.py --seeds 30 --pop 80 --gen 120 --workers 12
python code/export_dataset.py
echo "regenerated results/ and data/fronts_urban.csv"
