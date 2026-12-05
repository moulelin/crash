#!/bin/bash
# Catch-up script for RQ2 (cross diagnosis) and RQ4 (zero-execution verifier)
# Prerequisite: gen/hidden/probe of run_qwen_scale.sh are all finished (the whole Qwen3 family, 12/12)
#
# Usage: bash run_rq2_rq4.sh [llama|rq2|rq4|all]
#   llama  gen for Llama-3.1-8B-Instruct (GPU, vLLM tp=2 plus sandbox, a few hours)  <- prerequisite for RQ2
#   rq2    cross verbal diagnosis in both directions (Qwen8B<->Llama8B) plus the cross-model probe bonus (GPU)
#   rq4    best-of-n and the sandbox admission curve for every model (CPU, minutes, no GPU node needed)
#   all    llama, then rq2, then rq4
#
#   FORCE=1  recompute existing rq4 artifacts (cross_diag resumes on its own and ignores FORCE)
#
# Note: run inside the container, never source train-env (that venv was chewed up by a scratch purge)
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
TP=2
SANDBOX_WORKERS=32
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5            # kept in step with the Qwen sweep, do not lower it
DATA="lcb codeforces"

LLAMA="meta-llama/Llama-3.1-8B-Instruct"
LT=${LLAMA//\//_}
QWEN_ALL="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B"

# The same completeness check as run_qwen_scale.sh, so vLLM is never loaded for nothing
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

# ============ prerequisite: Llama-3.1-8B gen (GPU) ============
if [[ "$STAGE" == "llama" || "$STAGE" == "all" ]]; then
  if gen_done "$LLAMA"; then
    echo "[skip] gen ${LLAMA} (records already complete)"
  else
    "$PY" gen_diag.py --model "$LLAMA" --data $DATA --n $N --k $K --tp "$TP" \
      --sandbox-workers "$SANDBOX_WORKERS"
  fi
fi

# ============ RQ2: cross verbal diagnosis and cross-model probe (GPU) ============
if [[ "$STAGE" == "rq2" || "$STAGE" == "all" ]]; then
  # vLLM is loaded once per direction with both datasets passed in; cross_diag resumes internally by sample_id
  "$PY" cross_diag.py --diagnoser Qwen/Qwen3-8B --tp "$TP" --records \
    "results/records/${LT}__lcb.records.jsonl" \
    "results/records/${LT}__codeforces.records.jsonl"
  "$PY" cross_diag.py --diagnoser "$LLAMA" --tp "$TP" --records \
    "results/records/Qwen_Qwen3-8B__lcb.records.jsonl" \
    "results/records/Qwen_Qwen3-8B__codeforces.records.jsonl"

  # bonus: Qwen-14B hidden states reading Llama-8B code (the cross-model probe)
  for D in $DATA; do
    TAG="Qwen_Qwen3-14B__${LT}__${D}"
    if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
      echo "[skip] hidden $TAG"
    else
      "$PY" extract_hidden.py --model Qwen/Qwen3-14B \
        --records "results/records/${LT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 1 \
        --token-budget 16384 --layer-stride 2
    fi
    OUT="results/probes/${TAG}.last.probe.json"
    if [[ -z "$FORCE" && -f "$OUT" ]]; then
      echo "[skip] probe ${TAG}.last"
    else
      "$PY" train_probes.py --tag "$TAG" \
        --records "results/records/${LT}__${D}.records.jsonl" \
        --features-dir "$HIDDEN_DIR" --pool last --backend torch
    fi
  done
fi

# ============ Llama's own probe pipeline (GPU): the Llama row of T7 and a second-family runtime-error-gap data point ============
if [[ "$STAGE" == "llamaprobe" || "$STAGE" == "all" ]]; then
  for D in $DATA; do
    TAG="${LT}__${LT}__${D}"
    if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
      echo "[skip] hidden $TAG"
    else
      "$PY" extract_hidden.py --model "$LLAMA" \
        --records "results/records/${LT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --batch-size 4
    fi
    OUT="results/probes/${TAG}.last.probe.json"
    if [[ -z "$FORCE" && -f "$OUT" ]]; then
      echo "[skip] probe ${TAG}.last"
    else
      "$PY" train_probes.py --tag "$TAG" \
        --records "results/records/${LT}__${D}.records.jsonl" \
        --features-dir "$HIDDEN_DIR" --pool last --backend torch
    fi
  done
fi

# ============ RQ4: zero-execution verifier (CPU) ============
if [[ "$STAGE" == "rq4" || "$STAGE" == "all" ]]; then
  for M in $QWEN_ALL $LLAMA; do
    MT=${M//\//_}
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}.last"
      OOF="results/probes/${TAG}.oof.jsonl"
      OUT="results/rq4/${TAG}.rq4.json"
      if [[ ! -f "$OOF" ]]; then
        echo "[miss] $TAG has no oof (probe never ran), skipping"
        continue
      fi
      if [[ -z "$FORCE" && -f "$OUT" ]]; then
        echo "[skip] rq4 $TAG"
        continue
      fi
      "$PY" rq4_apply.py --oof "$OOF" \
        --records "results/records/${MT}__${D}.records.jsonl"
    done
  done
fi
