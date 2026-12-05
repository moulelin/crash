#!/usr/bin/env bash
# Regenerate the problem-only ("floor") states so the
# difficulty control can be scored on crash AUROC, not just on five-way macro-F1.
# One short forward per distinct problem, so this is minutes per checkpoint.
# Llama-70B is left out of the default list; it needs more than one H100.
#
#   apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_robustness_e1b_floor.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"

# meta-llama repos are gated; resolve them from the cached weights instead of
# hitting the Hub, which answers 401 without a token.
export HF_HOME="${HF_HOME:-${HF_CACHE}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B \
meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct \
meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3-14B Qwen/Qwen3-32B}"

for M in $MODELS; do
  echo "########## $M ##########"
  case "$M" in
    *32B*|*14B*) BS=4; DM=auto ;;
    *)           BS=8; DM=cuda ;;
  esac
  "$PY" extract_problemonly.py --model "$M" --batch-size "$BS" --device-map "$DM" \
    || echo "FAIL $M"
done
echo "ALL DONE"
