#!/usr/bin/env bash
# Runs the remaining GPU robustness analyses in order on one H100, after the
# problem-only extraction sweep has released the card.
#   1. the Llama-3.1-8B floor states that failed on a gated-repo 401
#   2. crash AUROC for the floor control, written to its own directory so the
#      first sweep's outputs are not overwritten
#   3. nested (fold-external) layer selection for the emission-position table
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"
export HF_HOME="${HF_HOME:-${HF_CACHE}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "########## step 1: Llama-3.1-8B floor states ##########"
"$PY" extract_problemonly.py --model meta-llama/Llama-3.1-8B-Instruct \
  --batch-size 8 --device-map cuda || echo "FAIL llama8b-floor"

echo "########## step 2: floor crash AUROC ##########"
CELLS=""
for M in Qwen_Qwen3-0.6B Qwen_Qwen3-1.7B Qwen_Qwen3-4B Qwen_Qwen3-8B \
         Qwen_Qwen3-14B Qwen_Qwen3-32B meta-llama_Llama-3.2-1B-Instruct \
         meta-llama_Llama-3.2-3B-Instruct meta-llama_Llama-3.1-8B-Instruct; do
  for D in lcb codeforces bigcodebench; do CELLS="$CELLS $M:$D"; done
done
"$PY" rq_baseline_re_auc.py --cells $CELLS --controls floor \
  --out-dir results/robustness/floor_re_auc --n-boot "${NBOOT:-10000}" \
  || echo "FAIL floor-auc"

echo "########## step 3: nested emission positions ##########"
"$PY" rq_positions_nested.py --backend torch || echo "FAIL positions-nested"

echo "CHAIN DONE"
