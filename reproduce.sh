#!/bin/sh
# Main protocol: grid.jsonl: 12 runs, the best-rate run of every batch (2 to 64) at 1 pass and at 12 passes,
# 7-27 s each on one CPU thread; they show the best batch moving from 8 to 32-64. Each loss is checked within 0.003.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
