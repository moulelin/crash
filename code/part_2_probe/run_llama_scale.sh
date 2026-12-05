#!/bin/bash
# Llama family scale curve: 1B -> 70B, mirroring the flow of run_qwen_scale.sh.
# Purpose: upgrade the scale-invariant runtime-error gap from a Qwen3 quirk to a cross-family regularity.
#
# Usage:  bash run_llama_scale.sh [gen|hidden|probe|scale|all]
#   FORCE=1   recompute existing artifacts
#   BIG=1     include 70B (needs a 4-card node: sinteractive --gres=gpu:4; skipped by default)
#
# Notes:
#   - meta-llama is a gated HF repo, so confirm the HF_HOME cache or the token is in place first
#   - the 8B gen/hidden/probe artifacts already exist from the rq2/llamaprobe stage and are skipped automatically
#   - run inside the container, never source train-env
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
TP=2
SANDBOX_WORKERS=32
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5            # same as the Qwen sweep, do not lower it
DATA="lcb codeforces"
BACKEND="${BACKEND:-torch}"

# Original meta-llama (needs token authorisation and an approved account). When authorisation fails, use the same-named unsloth/ mirror.
LLAMA_SMALL="meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct"
LLAMA_BIG="meta-llama/Llama-3.3-70B-Instruct"   # the HF cache already holds 3.3 (3.1-70B was never downloaded)
MODELS="$LLAMA_SMALL"
if [[ -n "$BIG" ]]; then
  NGPU=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
  if (( NGPU < 4 )); then
    echo "[warn] BIG=1 needs 4 cards (70B bf16 does not fit on two); only $NGPU present, skipping 70B"
  else
    MODELS="$MODELS $LLAMA_BIG"
    TP_BIG=4
  fi
fi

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
  for M in $MODELS; do
    if [[ -z "$FORCE" ]] && gen_done "$M"; then
      echo "[skip] gen ${M} (records already complete)"
      continue
    fi
    T=$TP; [[ "$M" == "$LLAMA_BIG" ]] && T=${TP_BIG:-4}
    "$PY" gen_diag.py --model "$M" --data $DATA --n $N --k $K --tp "$T" \
      --sandbox-workers "$SANDBOX_WORKERS"
  done
fi

# ============ Stage 2: HF forward pass for hidden states ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  # 1B/3B/8B fit on one card, so the two datasets run in parallel, one per card
  for M in $LLAMA_SMALL; do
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
  # 70B fills the whole node, so run serially (device-map auto, 80 layers at stride 2)
  if [[ -n "$TP_BIG" ]]; then
    MT=${LLAMA_BIG//\//_}
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}"
      if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
        echo "[skip] hidden $TAG"
        continue
      fi
      "$PY" extract_hidden.py --model "$LLAMA_BIG" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 1 \
        --token-budget 16384 --layer-stride 2
    done
  fi
fi

# ============ Stage 3: probe ============
if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
  for M in $MODELS; do
    MT=${M//\//_}
    PIDS=(); GPU=0
    for D in $DATA; do
      TAG="${MT}__${MT}__${D}"
      OUT="results/probes/${TAG}.last.probe.json"
      if [[ -z "$FORCE" && -f "$OUT" ]]; then
        echo "[skip] probe ${TAG}.last"
        continue
      fi
      CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=20 \
      OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20 \
        "$PY" train_probes.py --tag "$TAG" \
          --records "results/records/${MT}__${D}.records.jsonl" \
          --features-dir "$HIDDEN_DIR" --pool last --backend "$BACKEND" &
      PIDS+=($!)
      GPU=$(( (GPU + 1) % 2 ))
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
  done
fi

# ============ Stage 4: scale curve (CPU) ============
# scale_curve.py writes a filename without the family, so it would overwrite the Qwen version;
# the Llama run is therefore renamed first, then the Qwen version is regenerated to restore the original file.
if [[ "$STAGE" == "scale" || "$STAGE" == "all" ]]; then
  FIG=results/figures
  "$PY" scale_curve.py --pool last --family Llama
  for D in $DATA; do
    [[ -f "$FIG/fig5_scale__${D}.last.png" ]] && \
      mv "$FIG/fig5_scale__${D}.last.png" "$FIG/fig5_scale__${D}.last.llama.png"
  done
  [[ -f "$FIG/scale_summary.last.md" ]] && \
    mv "$FIG/scale_summary.last.md" "$FIG/scale_summary.last.llama.md"
  "$PY" scale_curve.py --pool last --family Qwen3   # restore the Qwen version
  echo "Llama curve -> $FIG/scale_summary.last.llama.md"
fi
