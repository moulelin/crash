#!/bin/bash
# CrashGate probe-triggered repair loop, Qwen family. Runs on GPU inside the container (8B on one card; 32B needs more memory or several cards).
# Usage:
#   bash run_repair_qwen.sh                       # defaults to Qwen3-8B / lcb / R=1 (the minimal viable set)
#   ROUNDS=3 bash run_repair_qwen.sh              # multi-round ablation (T2+F1 only)
#   MODELS="Qwen/Qwen3-8B Qwen/Qwen3-32B" DATA="lcb codeforces" bash run_repair_qwen.sh
#   MAXP=40 bash run_repair_qwen.sh              # smoke test: the first 40 eval problems only
# Extra arguments pass through: bash run_repair_qwen.sh --tau 0.4 --batch-size 4
set -e
cd "$(dirname "$0")"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODELS="${MODELS:-Qwen/Qwen3-8B}"          # across scales: add Qwen/Qwen3-32B
DATA="${DATA:-lcb}"                         # for robustness: add codeforces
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
