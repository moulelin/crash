#!/bin/bash
# Body of job B (the cure, transfer, CI, and MLP add-ons plus the 32B fewshot tail):
#   Phase 1  Qwen3-32B few-shot re/wa (device_map auto, both cards)
#   Phase 2  cure_sft LoRA cure (GPU0)  ||  transfer_probe + MLP (CPU) in parallel
#   Phase 3  bootstrap_ci (CPU)
# Needs 2 cards (pass physical numbers via CUDA_VISIBLE_DEVICES from outside).
set -e
cd "$(dirname "$0")"

PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
G0=${GPUS[0]}; G1=${GPUS[1]:-${GPUS[0]}}
NEVAL="${NEVAL:-200}"

# ---- Phase 1: 32B fewshot (both cards under device_map auto, datasets serially) ----
MT32="Qwen_Qwen3-32B"
for D in lcb codeforces; do
  if [[ -z "$FORCE" && -f "results/fewshot/${MT32}__${MT32}__${D}.fewshot.json" ]]; then
    echo "[skip] fewshot 32B $D"
    continue
  fi
  CUDA_VISIBLE_DEVICES=$G0,$G1 "$PY" fewshot_diag.py --model Qwen/Qwen3-32B \
    --data "$D" --n-eval "$NEVAL" --batch-size 4
done

# ---- Phase 2: cure (GPU0) || transfer+mlp (CPU) ----
PIDS=()
if [[ -n "$FORCE" || ! -f "results/cure/Qwen_Qwen3-8B.cure_summary.json" ]]; then
  CUDA_VISIBLE_DEVICES=$G0 "$PY" cure_sft.py --model Qwen/Qwen3-8B \
    --n-list 50,200,1000 --conditions re,norel --n-eval "$NEVAL" &
  PIDS+=($!)
else
  echo "[skip] cure_sft"
fi

(
  for M in Qwen/Qwen3-8B Qwen/Qwen3-14B; do
    MT=${M//\//_}
    if [[ -z "$FORCE" && -f "results/transfer/${MT}.transfer.json" ]]; then
      echo "[skip] transfer $MT"
      continue
    fi
    OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 \
      "$PY" transfer_probe.py --model "$M" \
        --datasets lcb codeforces bigcodebench
  done
) &
PIDS+=($!)
for pid in "${PIDS[@]}"; do wait "$pid"; done

# ---- Phase 3: bootstrap CI (CPU, full set) ----
OMP_NUM_THREADS=16 "$PY" bootstrap_ci.py --B 2000

echo "[run_cure_extras] done"
