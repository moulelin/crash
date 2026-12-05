#!/bin/bash
# Elicitation battery: six Qwen3 sizes x lcb/codeforces
#   elicit_diag.py  default/hint/binary/sc/think (vLLM)
#   fewshot_diag.py under the few-shot re/wa conditions (HF; 0.6B to 14B live here, 32B is too large and goes to job B)
# Needs 2 cards (pass physical numbers via CUDA_VISIBLE_DEVICES from outside, e.g. "2,3").
#
# Usage: bash run_elicit.sh
set -e
cd "$(dirname "$0")"

PY="${PY:-python3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
G0=${GPUS[0]}; G1=${GPUS[1]:-${GPUS[0]}}
NEVAL="${NEVAL:-200}"

QWEN_1GPU="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B"

elicit_done() {  # $1=model
  local MT=${1//\//_}
  [[ -f "results/elicit/${MT}__${MT}__lcb.elicit.json" && \
     -f "results/elicit/${MT}__${MT}__codeforces.elicit.json" ]]
}
fewshot_done() {  # $1=model $2=data
  local MT=${1//\//_}
  [[ -f "results/fewshot/${MT}__${MT}__$2.fewshot.json" ]]
}

# ---- Phase 1: elicit, single-card models two at a time (each process runs lcb then codeforces) ----
MODELS=($QWEN_1GPU)
i=0
while [[ $i -lt ${#MODELS[@]} ]]; do
  PIDS=()
  for g in "$G0" "$G1"; do
    [[ $i -ge ${#MODELS[@]} ]] && break
    M=${MODELS[$i]}; i=$((i+1))
    if [[ -z "$FORCE" ]] && elicit_done "$M"; then
      echo "[skip] elicit $M"
      continue
    fi
    CUDA_VISIBLE_DEVICES=$g "$PY" elicit_diag.py --model "$M" \
      --data lcb codeforces --tp 1 --n-eval "$NEVAL" &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
done

# ---- Phase 2: 32B elicit, tp=2 over both cards ----
if [[ -n "$FORCE" ]] || ! elicit_done "Qwen/Qwen3-32B"; then
  CUDA_VISIBLE_DEVICES=$G0,$G1 "$PY" elicit_diag.py --model Qwen/Qwen3-32B \
    --data lcb codeforces --tp 2 --n-eval "$NEVAL" --gpu-mem 0.92
else
  echo "[skip] elicit Qwen/Qwen3-32B"
fi

# ---- Phase 3: fewshot (HF), one card each for lcb and codeforces per model ----
for M in $QWEN_1GPU; do
  PIDS=()
  if [[ -n "$FORCE" ]] || ! fewshot_done "$M" lcb; then
    CUDA_VISIBLE_DEVICES=$G0 "$PY" fewshot_diag.py --model "$M" --data lcb \
      --n-eval "$NEVAL" &
    PIDS+=($!)
  fi
  if [[ -n "$FORCE" ]] || ! fewshot_done "$M" codeforces; then
    CUDA_VISIBLE_DEVICES=$G1 "$PY" fewshot_diag.py --model "$M" --data codeforces \
      --n-eval "$NEVAL" &
    PIDS+=($!)
  fi
  for pid in "${PIDS[@]}"; do wait "$pid"; done
done

echo "[run_elicit] done"
