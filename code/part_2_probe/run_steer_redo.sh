#!/bin/bash
# Redo of the steering causal test.
# Diagnosis of the failure: in steer_diag the unit of alpha is a multiple of that layer's median residual norm.
#   The original run used --alphas 0,2,4,8,16 at layer 22 alone, so even alpha=2 was 2x the residual norm,
#   which smashed the residual stream outright and gave unparsed=1.00 (the mouth never formed a sentence, let alone changed its answer).
# The fix: a fine sub-1 sweep over several mid-to-late layers, looking for the window that changes the answer without breaking it; codeforces is added along the way.
#
# Usage: bash run_steer_redo.sh [model] [data...]
#   defaults to Qwen/Qwen3-8B on lcb and codeforces
#   LAYERS / ALPHAS / NEVAL can be overridden, e.g. ALPHAS=0,0.1,0.25,0.5 bash run_steer_redo.sh
#
# Reading: P(say RE|true RE) rising with alpha under re_diff while random stays flat is causal evidence;
#       if P(say RE|true non-RE) climbs just as fast or unparsed rises, that alpha is void and a smaller one should be read instead.
# Run inside the container, never source train-env.
set -e
cd "$(dirname "$0")"

PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL="${1:-Qwen/Qwen3-8B}"
[[ $# -gt 0 ]] && shift
DATA="${*:-lcb codeforces}"
LAYERS="${LAYERS:-14,20,26,32}"
ALPHAS="${ALPHAS:-0,0.25,0.5,0.75,1,1.5}"
NEVAL="${NEVAL:-200}"

for D in $DATA; do
  echo "========== steer redo: $MODEL / $D  (layers=$LAYERS alphas=$ALPHAS) =========="
  "$PY" steer_diag.py --model "$MODEL" --data "$D" \
    --layers "$LAYERS" --alphas "$ALPHAS" --n-eval "$NEVAL" --batch-size 8
done
