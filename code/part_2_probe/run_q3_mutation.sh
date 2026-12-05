#!/bin/bash
# Semantic-pair control (tag: q3): edit-distance-matched RE vs WA mutations under a frozen probe.
# Runs on one GPU node (one 80 GB device is enough for Qwen3-8B):
#   cd $REPO_ROOT/code/part_2_probe && bash run_q3_mutation.sh
# Override: MODEL=Qwen/Qwen3-14B DATA=codeforces N_BASES=200 bash run_q3_mutation.sh
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional virtualenv
source ../../env.sh

MODEL=${MODEL:-Qwen/Qwen3-8B}
DATA=${DATA:-lcb}
N_BASES=${N_BASES:-200}
WORKERS=${WORKERS:-16}
STEM="${MODEL//\//_}__${DATA}"
REC="results/records/${STEM}.records.jsonl"
PAIRS="results/mutations/${STEM}.pairs.jsonl"

# 1) generated programs + sandbox labels (+ verbal diagnosis), resumable by sample_id
if [ ! -s "$REC" ]; then
  python gen_diag.py --model "$MODEL" --data "$DATA" --k 5 --tp 1 --sandbox-workers "$WORKERS"
else
  echo "[skip] $REC"
fi

# 2) CPU: mutate passing bases, execute, keep one edit-distance-matched RE/WA pair per base
if [ ! -s "$PAIRS" ]; then
  python mut_build.py --records "$REC" --data "$DATA" --tokenizer "$MODEL" \
    --n-bases "$N_BASES" --workers "$WORKERS"
else
  echo "[skip] $PAIRS"
fi

# 3) GPU: frozen 5-way probe (grouped folds over the records) + TF-IDF surface on the pairs
python mut_probe.py --model "$MODEL" --records "$REC" --pairs "$PAIRS" ${LAYER:+--layer $LAYER}
