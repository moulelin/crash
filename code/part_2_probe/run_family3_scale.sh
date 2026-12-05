#!/bin/bash
# Third-family scale curve, with presets:
#   FAMILY=olmo2  (default) allenai OLMo-2 1B/7B/13B/32B, not gated, Tulu-3 post-training recipe
#   FAMILY=gemma3 google Gemma-3 1B/4B/12B/27B, gated, accept the license on the HF site first
# Closes off the confound that the first two families share an instruction-tuning recipe.
# Needs 2 cards (pass physical numbers via CUDA_VISIBLE_DEVICES from outside, e.g. "0,1").
#
# Usage:  bash run_family3_scale.sh [gen|hidden|probe|all]
#   FORCE=1 recompute existing artifacts;  FAMILY=gemma3 switches family
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
TP=2
SANDBOX_WORKERS="${SANDBOX_WORKERS:-32}"
NTHREADS=16
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5
DATA="lcb codeforces bigcodebench"
POOLS="${POOLS:-last}"
BACKEND="${BACKEND:-torch}"
FAMILY="${FAMILY:-olmo2}"

if [[ "$FAMILY" == "olmo2" ]]; then
  # 1B/7B/13B fit hidden on one card; 32B uses both with device-map auto
  F3_SMALL="allenai/OLMo-2-0425-1B-Instruct allenai/OLMo-2-1124-7B-Instruct allenai/OLMo-2-1124-13B-Instruct"
  F3_BIG="allenai/OLMo-2-0325-32B-Instruct"
elif [[ "$FAMILY" == "gemma3" ]]; then
  F3_SMALL="google/gemma-3-1b-it google/gemma-3-4b-it google/gemma-3-12b-it"
  F3_BIG="google/gemma-3-27b-it"
else
  echo "unknown FAMILY=$FAMILY"; exit 1
fi
F3_ALL="$F3_SMALL $F3_BIG"
echo "[family3] FAMILY=$FAMILY models: $F3_ALL"

gen_done() {
  "$PY" - "$1" "$N" "$K" $DATA <<'PYEOF'
import sys, os, json
sys.path.insert(0, os.path.join("..", "part_1", "common"))
import data_loaders as DS
model, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
mt = model.replace("/", "_")
for d in sys.argv[4:]:
    path = os.path.join("results", "records", f"{mt}__{d}.records.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["sample_id"])
            except Exception:
                pass
    items = DS.load_dataset_unified(d, n, None)
    missing = sum(1 for it in items for j in range(k)
                  if f"{it['id']}#s{j}" not in done)
    if missing:
        print(f"  [todo] {mt}/{d}: missing {missing} samples")
        sys.exit(1)
sys.exit(0)
PYEOF
}

# ============ Stage 1: vLLM generation, sandbox, verbal self-diagnosis ============
if [[ "$STAGE" == "gen" || "$STAGE" == "all" ]]; then
  for M in $F3_ALL; do
    if [[ -z "$FORCE" ]] && gen_done "$M"; then
      echo "[skip] gen ${M} (records already complete)"
      continue
    fi
    "$PY" gen_diag.py --model "$M" --data $DATA --n $N --k $K --tp "$TP" \
      --sandbox-workers "$SANDBOX_WORKERS"
  done
fi

IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"

# ============ Stage 2: HF forward pass for hidden states ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  for M in $F3_SMALL; do
    MT=${M//\//_}
    PIDS=(); GI=0
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}"
      if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
        echo "[skip] hidden $TAG"
        continue
      fi
      CUDA_VISIBLE_DEVICES=${GPUS[$GI]} "$PY" extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --batch-size 4 &
      PIDS+=($!)
      GI=$(( (GI + 1) % ${#GPUS[@]} ))
      if [[ ${#PIDS[@]} -ge 2 ]]; then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
  done
  for M in $F3_BIG; do
    MT=${M//\//_}
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}"
      if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
        echo "[skip] hidden $TAG"
        continue
      fi
      "$PY" extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 2 \
        --token-budget 16384 --layer-stride 2
    done
  done
fi

# ============ Stage 3: probe + baselines ============
if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
  for M in $F3_ALL; do
    MT=${M//\//_}
    PIDS=(); GI=0
    for D in $DATA; do
      (
        for POOL in $POOLS; do
          TAG="${MT}__${MT}__${D}"
          OUT="results/probes/${TAG}.${POOL}.probe.json"
          if [[ -z "$FORCE" && -f "$OUT" ]]; then
            echo "[skip] probe ${TAG}.${POOL}"
            continue
          fi
          CUDA_VISIBLE_DEVICES=${GPUS[$GI]} OMP_NUM_THREADS=$NTHREADS \
          OPENBLAS_NUM_THREADS=$NTHREADS MKL_NUM_THREADS=$NTHREADS \
            "$PY" train_probes.py --tag "$TAG" \
              --records "results/records/${MT}__${D}.records.jsonl" \
              --features-dir "$HIDDEN_DIR" --pool "$POOL" --backend "$BACKEND"
        done
      ) &
      PIDS+=($!)
      GI=$(( (GI + 1) % ${#GPUS[@]} ))
      if [[ ${#PIDS[@]} -ge 2 ]]; then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
  done
fi

echo "[run_family3_scale] done ($STAGE, FAMILY=$FAMILY)"
