#!/bin/bash
# =====================================================================
# run_e1_positions.sh: E1 mechanism experiment, position-resolved probing
# The survival curve of the crash signal, cross-position transfer, and same-position say-know at ans_pre_label.
# Validate the pipeline on a small model (0.6B) first, then scale up.
#
# Usage: bash run_e1_positions.sh "Qwen/Qwen3-0.6B" "lcb codeforces" [extract|probe|all]
#   FORCE=1          recompute existing artifacts
#   EXTRACT_ARGS=... passed through to extract_positions.py (e.g. --layer-stride 2 --device-map auto)
#   BACKEND=sklearn  run the probe on CPU
# =====================================================================
set -e
cd "$(dirname "$0")"

MODELS="${1:?usage: run_e1_positions.sh \"<models>\" [datasets] [stage]}"
DATA="${2:-lcb codeforces}"
STAGE="${3:-all}"
PY="${PY:-python3}"
POSDIR=${SCRATCH_ROOT}/positions
mkdir -p results/positions

for M in $MODELS; do
  MT=${M//\//_}
  for D in $DATA; do
    TAG="${MT}__${MT}__${D}"
    REC="results/records/${MT}__${D}.records.jsonl"
    if [[ ! -f "$REC" ]]; then
      echo "[miss] no records: $REC (run gen first)"; continue
    fi

    if [[ "$STAGE" == "extract" || "$STAGE" == "all" ]]; then
      if [[ -z "${FORCE:-}" && -f "$POSDIR/${TAG}.positions.info.json" ]]; then
        echo "[skip] extract $TAG"
      else
        echo "=== extract $TAG $(date '+%F %T') ==="
        "$PY" extract_positions.py --model "$M" --records "$REC" \
          --tag "$TAG" --out-dir "$POSDIR" ${EXTRACT_ARGS:-}
      fi
    fi

    if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
      OUT="results/positions/${TAG}.positions.probe.json"
      if [[ -z "${FORCE:-}" && -f "$OUT" ]]; then
        echo "[skip] probe $TAG"
      else
        echo "=== probe $TAG $(date '+%F %T') ==="
        "$PY" probe_positions.py --tag "$TAG" --records "$REC" \
          --features-dir "$POSDIR" --backend "${BACKEND:-torch}"
      fi
    fi
  done
done
echo "=== e1 done $(date '+%F %T') ==="
