#!/bin/bash
# Qwen scale-curve sweep: 0.6B -> 32B (2 GPU + 40 CPU)
# Resource use: gen runs vLLM at tp=2 with 32 sandbox processes; hidden/probe split the lcb and
# codeforces datasets across the two cards in parallel (except hidden for 14B/32B, where one model needs both cards).
# Tests preregistered hypothesis (b), that a larger model knows more (probe rises) without saying more (verbal stays flat).
#
# Usage:  bash run_qwen_scale.sh [gen|hidden|probe|scale|all]
#   FORCE=1  recompute existing gen/hidden/probe artifacts
#   POOLS="last codemean"  change the probe pooling (only last by default, which is enough for the scale curve)
#   BACKEND=sklearn        use this when running probe on a CPU node
#
# Rough stage timings (2x H100):
#   gen    one night (6 models x 2 datasets x about 450 problems x k=5; the finished 8B is skipped)
#   hidden half a day
#   probe  a few hours (torch backend)
#   scale  minutes (CPU)
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"   # the container only has python3; override with PY=python
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"   # pinned to 2 cards
TP=2                # vLLM tensor parallel size
SANDBOX_WORKERS=32  # 40 CPUs, leaving 8 for the main process
NTHREADS=20         # the two parallel probe jobs take half the CPU threads each
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5            # the source of the within-problem control, do not lower it
DATA="lcb codeforces"
POOLS="${POOLS:-last}"
BACKEND="${BACKEND:-torch}"

QWEN_SMALL="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B"
QWEN_BIG="Qwen/Qwen3-14B Qwen/Qwen3-32B"
QWEN_ALL="$QWEN_SMALL $QWEN_BIG"

# Decide precisely whether a model's records already hold all N x K samples (matching the todo logic of gen_diag),
# so vLLM is never loaded just to discover there is nothing to run.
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
  for M in $QWEN_ALL; do
    if [[ -z "$FORCE" ]] && gen_done "$M"; then
      echo "[skip] gen ${M} (records already complete)"
      continue
    fi
    "$PY" gen_diag.py --model "$M" --data $DATA --n $N --k $K --tp "$TP" \
      --sandbox-workers "$SANDBOX_WORKERS"
  done
fi

# ============ Stage 2: HF forward pass for hidden states ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  # small models fit on one card, so the two datasets run in parallel, one per card
  for M in $QWEN_SMALL; do
    MT=${M//\//_}
    PIDS=(); GPU=0
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}"
      if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
        echo "[skip] hidden $TAG"
        continue
      fi
      CUDA_VISIBLE_DEVICES=$GPU "$PY" extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --batch-size 4 &
      PIDS+=($!)
      GPU=$(( (GPU + 1) % 2 ))
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
  done
  # 14B/32B need both cards for one model (device-map auto), so run serially
  for M in $QWEN_BIG; do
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
  # one dataset per card with half the CPU threads each; poolings run serially within a card
  for M in $QWEN_ALL; do
    MT=${M//\//_}
    PIDS=(); GPU=0
    for D in $DATA; do
      (
        for POOL in $POOLS; do
          TAG="${MT}__${MT}__${D}"
          OUT="results/probes/${TAG}.${POOL}.probe.json"
          if [[ -z "$FORCE" && -f "$OUT" ]]; then
            echo "[skip] probe ${TAG}.${POOL}"
            continue
          fi
          CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=$NTHREADS \
          OPENBLAS_NUM_THREADS=$NTHREADS MKL_NUM_THREADS=$NTHREADS \
            "$PY" train_probes.py --tag "$TAG" \
              --records "results/records/${MT}__${D}.records.jsonl" \
              --features-dir "$HIDDEN_DIR" --pool "$POOL" --backend "$BACKEND"
        done
      ) &
      PIDS+=($!)
      GPU=$(( (GPU + 1) % 2 ))
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
  done
fi

# ============ Stage 4: scale-curve analysis (CPU) ============
if [[ "$STAGE" == "scale" || "$STAGE" == "all" ]]; then
  "$PY" scale_curve.py --pool last
fi
