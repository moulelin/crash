#!/usr/bin/env bash
# Crash-class (RE-vs-rest) AUROC for the probe and all controls.
# Reuses stored outer folds + hidden states, so no generation and no sandbox.
# GPU is not needed; the shuffle control is a CPU logistic fit at the fold layer.
#
#   apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_robustness_e1.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"

QWEN="Qwen_Qwen3-0.6B Qwen_Qwen3-1.7B Qwen_Qwen3-4B Qwen_Qwen3-8B Qwen_Qwen3-14B Qwen_Qwen3-32B"
LLAMA="meta-llama_Llama-3.2-1B-Instruct meta-llama_Llama-3.2-3B-Instruct meta-llama_Llama-3.1-8B-Instruct meta-llama_Llama-3.3-70B-Instruct"
DATA="${DATA:-lcb codeforces bigcodebench}"

CELLS=""
for M in $QWEN $LLAMA; do
  for D in $DATA; do
    CELLS="$CELLS $M:$D"
  done
done

echo "cells:$(echo $CELLS | wc -w)"
"$PY" rq_baseline_re_auc.py --cells $CELLS --n-boot "${NBOOT:-10000}"
