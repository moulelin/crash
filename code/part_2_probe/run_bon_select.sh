#!/usr/bin/env bash
# Strengthened RQ4 best-of-n: compute decidable-subset pass@1, crash attribution, and a paired
# bootstrap CI over existing records and probe OOF, then pool across cells into the paper's main table.
# Pure CPU, no GPU and no regeneration. Artifacts go to results/rq4/*.bon.json and POOLED.bon.json.
#
#   bash run_bon_select.sh
set -euo pipefail
cd "$(dirname "$0")"

OOF_DIR=results/probes
REC_DIR=results/records
OUT_DIR=results/rq4
mkdir -p "$OUT_DIR"

# Use the OOF of per-model probes only (encoder == generating model), skipping cross-model OOF.
for oof in "$OOF_DIR"/*.last.oof.jsonl; do
  base=$(basename "$oof")
  enc=$(echo "$base"   | sed -E 's/^(.*)__\1__(.*)\.last\.oof\.jsonl/\1/')
  bench=$(echo "$base" | sed -E 's/^(.*)__\1__(.*)\.last\.oof\.jsonl/\2/')
  rec="$REC_DIR/${enc}__${bench}.records.jsonl"
  if [ "$enc" = "$base" ] || [ ! -f "$rec" ]; then
    echo "skip $base (cross-model OOF or missing records)"
    continue
  fi
  echo "=== $enc / $bench ==="
  python3 bon_select.py --out-dir "$OUT_DIR" --oof "$oof" --records "$rec"
done

echo
echo "################# pooled main table #################"
python3 bon_select.py --out-dir "$OUT_DIR" --aggregate "$OUT_DIR/*.bon.json"
