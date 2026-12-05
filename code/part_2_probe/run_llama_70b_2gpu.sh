#!/bin/bash
# Llama-3.3-70B on 2x H100 (run_llama_scale.sh hard-codes 4 cards for 70B, hence a separate file).
# The bf16 weights are about 140GB against 160GB across two cards, so gen has only about 5GB of KV cache per card, which works but is slow;
# in the hidden stage device-map auto offloads the layers that do not fit to CPU, equally slow but it does produce results.
#
# Usage:  bash run_llama_70b_2gpu.sh [gen|hidden|probe|scale|all]
#   FORCE=1            recompute existing artifacts
#   GPU_MEM=0.95       lower this when gen runs out of memory (0.97 by default)
#   MAXLEN=8192        lower this when the KV cache cannot hold one longest sequence (12288 by default)
#
# Run inside the container, never source train-env.
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
SANDBOX_WORKERS=32
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5
DATA="lcb codeforces"
BACKEND="${BACKEND:-torch}"
GPU_MEM="${GPU_MEM:-0.97}"
MAXLEN="${MAXLEN:-12288}"

M="meta-llama/Llama-3.3-70B-Instruct"
MT=${M//\//_}

# ============ Stage 1: vLLM generation, sandbox, verbal self-diagnosis ============
# Differences from run_llama_scale.sh: tp=2, gpu-mem pushed to the limit, max-model-len lowered to 12288
# (at the default 16384 the KV cache may not hold one full sequence; 12288 still covers prompt plus 4096 generated).
if [[ "$STAGE" == "gen" || "$STAGE" == "all" ]]; then
  "$PY" gen_diag.py --model "$M" --data $DATA --n $N --k $K --tp 2 \
    --gpu-mem "$GPU_MEM" --max-model-len "$MAXLEN" \
    --sandbox-workers "$SANDBOX_WORKERS"
fi

# ============ Stage 2: HF forward pass for hidden states (device-map auto, serial) ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  for D in $DATA; do
    TAG="${MT}__${MT}__${D}"
    if [[ -z "$FORCE" && -f "$HIDDEN_DIR/${TAG}.info.json" ]]; then
      echo "[skip] hidden $TAG"
      continue
    fi
    "$PY" extract_hidden.py --model "$M" \
      --records "results/records/${MT}__${D}.records.jsonl" \
      --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 1 \
      --token-budget 8192 --layer-stride 2
  done
fi

# ============ Stage 3: probe ============
if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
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
fi

# ============ Stage 4: scale curve (CPU, same renaming logic as run_llama_scale.sh) ============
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
  echo "Llama four-point curve -> $FIG/scale_summary.last.llama.md"
fi
