#!/usr/bin/env bash
# Re-run everything and check the tables against the deposited copies.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
python code/compare_results.py
