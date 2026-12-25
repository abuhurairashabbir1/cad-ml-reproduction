#!/usr/bin/env bash
# Re-run every experiment in order and save each console log to results/logs/.
# Usage (Git Bash, from the project root):  bash run_all.sh
set -e
PY=".venv/Scripts/python.exe"
mkdir -p results/logs
cd src
for exp in experiment1_main experiment2_repeated experiment3_split_ratio experiment4_scaling_leakage experiment5_knn_k; do
  echo "== $exp"
  "../$PY" "$exp.py" 2>&1 | tee "../results/logs/$exp.log"
done
