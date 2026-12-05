#!/bin/bash
# Extra runtime-error analyses E1/E3/E5 on one GPU node, run after run_q3_mutation.sh
# (reuses its records, cached last-token features, and fixed probe layer).
# Usage: bash run_re_extras.sh      (MODEL / DATA overridable)
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional virtualenv
source ../../env.sh

MODEL=${MODEL:-Qwen/Qwen3-8B}
DATA=${DATA:-lcb}
WORKERS=${WORKERS:-16}
MT="${MODEL//\//_}"
REC="results/records/${MT}__${DATA}.records.jsonl"
Q3="results/mutations/${MT}__${DATA}.q3.json"
# last-token features at every 2nd layer (same tag and stride mut_probe reuses)
if [ ! -s "$SCRATCH_ROOT/hidden/${MT}__${MT}__${DATA}.last.f16.npy" ]; then
  python extract_hidden.py --model "$MODEL" --records "$REC" --layer-stride 2
fi
# layer: Q3's if it already ran, else rq_re_extras selects it by the same OOF macro-F1 sweep
LAYER_ARG=""
[ -s "$Q3" ] && LAYER_ARG="--layer $(python -c "import json;print(json.load(open('$Q3'))['layer'])")"
python rq_re_extras.py --model "$MODEL" --records "$REC" --data "$DATA" --workers "$WORKERS" $LAYER_ARG
