#!/bin/bash
# Llama-3.3-70B scale-curve point (4-card version, an upgrade of run_llama_70b_2gpu.sh).
# 4x H100(80G) = 320GB: the bf16 weights at about 140GB fit comfortably with no CPU offload.
#   gen    : tp=4 with ample KV cache, max-model-len stays at the default 16384
#   hidden : device-map auto spreads the 80 layers over 4 cards (pipeline parallel) with no CPU offload, far faster than 2 cards
#   probe  : CPU/torch, the two datasets run in parallel on GPU 0 and 1
#   scale  : recompute the four-point Llama curve (1B/3B/8B/70B), renamed so it does not overwrite the Qwen version
#   rq4    : the 70B best-of-n admission curve (CPU, minutes)
#
# Usage:  bash run_llama_70b_4gpu.sh [gen|hidden|probe|scale|rq4|all]
#   FORCE=1      recompute existing artifacts
#   GPU_MEM=0.90 lower this when gen runs out of memory (0.90 by default)
#   MAXLEN=16384 lower this when the KV cache cannot hold the longest sequence (16384 by default)
#
# Run inside the container, never source train-env.
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
SANDBOX_WORKERS=32
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=5
DATA="lcb codeforces"
BACKEND="${BACKEND:-torch}"
GPU_MEM="${GPU_MEM:-0.90}"
MAXLEN="${MAXLEN:-16384}"

M="meta-llama/Llama-3.3-70B-Instruct"
MT=${M//\//_}

# ============ Stage 1: vLLM generation, sandbox, verbal self-diagnosis ============
if [[ "$STAGE" == "gen" || "$STAGE" == "all" ]]; then
  "$PY" gen_diag.py --model "$M" --data $DATA --n $N --k $K --tp 4 \
    --gpu-mem "$GPU_MEM" --max-model-len "$MAXLEN" \
    --sandbox-workers "$SANDBOX_WORKERS"
fi

# ============ Stage 2: HF forward pass for hidden states (device-map auto, 4-card pipeline) ============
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
      --token-budget 16384 --layer-stride 2
  done
fi

# ============ Stage 3: probe (the two datasets run in parallel on GPU 0 and 1) ============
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

# ============ Stage 5: RQ4 zero-execution verifier (CPU, minutes) ============
if [[ "$STAGE" == "rq4" || "$STAGE" == "all" ]]; then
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
fi
