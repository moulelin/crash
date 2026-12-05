#!/bin/bash
# n=8 best-of-n regeneration pipeline (a new experiment; run_2xh100.sh is left untouched).
# Purpose: raise the best-of-n candidate count from k=5 to n=8 and complete the strengthened RQ4 analysis
#       (decidable-subset pass@1, crash attribution, the probe/logprob combination, and the within-problem probe).
# Differences from run_2xh100.sh: K=8, the data includes bigcodebench, and there are two extra analysis stages (wp and bon).
#
# Stages: gen | hidden | probe | wp | bon | all
# Usage: bash run_n8_pipeline.sh gen      # regenerate first (GPU, the expensive part)
#       bash run_n8_pipeline.sh hidden   # then extract hidden states (GPU)
#       bash run_n8_pipeline.sh probe    # standard probe (GPU torch / CPU sklearn)
#       bash run_n8_pipeline.sh wp       # within-problem probe (CPU is fine; add --pca 256 for large models)
#       bash run_n8_pipeline.sh bon      # best-of-n main table and pooling (CPU)
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450
K=8                       # <- n=8 candidates (was 5)
DATA="lcb codeforces bigcodebench"

QWEN="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B"
LLAMA="meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct"
# 70B has its own multi-card script (run_llama_70b_4gpu.sh) and is not in this loop
ALL_MODELS="$QWEN $LLAMA"
BACKEND=torch             # GPU node; switch to sklearn on pure CPU

# ============ Stage 1: regenerate at k=8 (GPU, vLLM) ============
if [[ "$STAGE" == "gen" || "$STAGE" == "all" ]]; then
  python gen_diag.py --model $ALL_MODELS --data $DATA --n $N --k $K --tp 2
fi

# ============ Stage 2: extract hidden states (GPU, HF forward pass) ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  for M in $ALL_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      python extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 2 --layer-stride 2
    done
  done
fi

# ============ Stage 3: standard probe (T2 OOF p_pass) ============
if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
  for M in $ALL_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      python train_probes.py --tag "${MT}__${MT}__${D}" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --features-dir "$HIDDEN_DIR" --pool last --backend $BACKEND
    done
  done
fi

# ============ Stage 4: within-problem probe (per-problem demeaning) ============
# Fixes the difficulty confound of best-of-n; produces *.last.wp.oof.jsonl
# On pure CPU a large model (d=4096) is slow and lbfgs struggles to converge, so --pca 256 speeds it up and converges.
if [[ "$STAGE" == "wp" || "$STAGE" == "all" ]]; then
  for M in $ALL_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      python wp_probe.py --tag "${MT}__${MT}__${D}" \
        --features-dir "$HIDDEN_DIR" --pool last --pca 256
    done
  done
fi

# ============ Stage 5: best-of-n main table (CPU) ============
# Run once over the standard probe OOF and once over the within-problem OOF, then pool each.
if [[ "$STAGE" == "bon" || "$STAGE" == "all" ]]; then
  for SUF in last.oof last.wp.oof; do
    OUT="results/rq4_${SUF//./_}"
    mkdir -p "$OUT"
    for M in $ALL_MODELS; do
      MT=${M//\//_}
      for D in $DATA; do
        OOF="results/probes/${MT}__${MT}__${D}.${SUF}.jsonl"
        [[ -f "$OOF" ]] && python bon_select.py --out-dir "$OUT" \
          --oof "$OOF" --records "results/records/${MT}__${D}.records.jsonl"
      done
    done
    echo "##### POOLED ($SUF) #####"
    python bon_select.py --out-dir "$OUT" --aggregate "$OUT/*.bon.json"
  done
fi
