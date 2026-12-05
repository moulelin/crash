#!/bin/bash
# CrashGate probe-triggered repair loop, Llama-3 family (cross-family check). Runs on GPU inside the container (8B on one card; 70B needs several).
# Usage:
#   bash run_repair_llama.sh                      # defaults to Llama-3.1-8B / lcb / R=1
#   ROUNDS=3 bash run_repair_llama.sh
#   MODELS="meta-llama/Llama-3.1-8B-Instruct meta-llama/Llama-3.3-70B-Instruct" DATA="lcb codeforces" bash run_repair_llama.sh
#   MAXP=40 bash run_repair_llama.sh             # smoke test
# The cross-family probe ablation (repairing Llama code with a Qwen-trained probe) can be added later via --probe-tag on repair_loop.py.
set -e
cd "$(dirname "$0")"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODELS="${MODELS:-meta-llama/Llama-3.1-8B-Instruct}"
DATA="${DATA:-lcb}"
ROUNDS="${ROUNDS:-1}"
MAXP="${MAXP:-0}"

for m in $MODELS; do
  for d in $DATA; do
    echo "========== repair loop: $m / $d (rounds=$ROUNDS, max-problems=$MAXP) =========="
    "$PY" repair_loop.py --model "$m" --data "$d" --rounds "$ROUNDS" \
      --max-problems "$MAXP" "$@"
  done
done
echo "done -> results/repair/*.repair.json + results/repair/figs/*.png"
