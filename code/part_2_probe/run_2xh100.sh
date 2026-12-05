#!/bin/bash
# Full Say-Know Gap pipeline (2 x H100). Run the stages in order; every stage resumes from where it stopped.
# Usage: bash run_2xh100.sh [stage]   stage = gen | hidden | probe | rq2 | rq4 | plot | all
set -e
cd "$(dirname "$0")"

STAGE="${1:-all}"
HIDDEN_DIR=${SCRATCH_ROOT}/hidden
N=450          # problems per dataset
K=5            # samples per problem (the within-problem control; it cannot be recovered later, so do not lower it)
DATA="lcb codeforces"

SMALL_MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B"
BIG_MODELS="Qwen/Qwen3-14B Qwen/Qwen3-32B"
LLAMA="meta-llama/Llama-3.1-8B-Instruct"
ALL_MODELS="$SMALL_MODELS $BIG_MODELS $LLAMA"

# ============ Stage 1: vLLM generation, sandbox, verbal self-diagnosis ============
if [[ "$STAGE" == "gen" || "$STAGE" == "all" ]]; then
  # small models would fit on one card, but tp=2 is faster and uniform, and serial is the least trouble
  python gen_diag.py --model $SMALL_MODELS $LLAMA --data $DATA --n $N --k $K --tp 2
  python gen_diag.py --model $BIG_MODELS --data $DATA --n $N --k $K --tp 2
fi

# ============ Stage 2: HF forward pass for hidden states ============
if [[ "$STAGE" == "hidden" || "$STAGE" == "all" ]]; then
  for M in $SMALL_MODELS $LLAMA; do
    MT=${M//\//_}
    for D in $DATA; do
      python extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --batch-size 4
    done
  done
  for M in $BIG_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      python extract_hidden.py --model "$M" \
        --records "results/records/${MT}__${D}.records.jsonl" \
        --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 2 \
        --token-budget 16384 --layer-stride 2
    done
  done
fi

# ============ Stage 3: probe + baselines ============
# On a GPU node use the torch backend (an order of magnitude faster); on a pure CPU node set BACKEND to sklearn
BACKEND=torch
if [[ "$STAGE" == "probe" || "$STAGE" == "all" ]]; then
  for M in $ALL_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      for POOL in last codemean promptmean; do
        python train_probes.py --tag "${MT}__${MT}__${D}" \
          --records "results/records/${MT}__${D}.records.jsonl" \
          --features-dir "$HIDDEN_DIR" --pool $POOL --backend $BACKEND
      done
    done
  done
fi

# ============ RQ2: cross verbal diagnosis (Qwen <-> Llama, 8B against 8B) ============
if [[ "$STAGE" == "rq2" || "$STAGE" == "all" ]]; then
  for D in $DATA; do
    python cross_diag.py --diagnoser Qwen/Qwen3-8B --tp 2 \
      --records "results/records/meta-llama_Llama-3.1-8B-Instruct__${D}.records.jsonl"
    python cross_diag.py --diagnoser meta-llama/Llama-3.1-8B-Instruct --tp 2 \
      --records "results/records/Qwen_Qwen3-8B__${D}.records.jsonl"
  done
  # bonus: cross-model probe (Qwen-14B hidden states reading Llama-8B code)
  for D in $DATA; do
    python extract_hidden.py --model Qwen/Qwen3-14B \
      --records "results/records/meta-llama_Llama-3.1-8B-Instruct__${D}.records.jsonl" \
      --out-dir "$HIDDEN_DIR" --device-map auto --batch-size 2 --layer-stride 2
    python train_probes.py \
      --tag "Qwen_Qwen3-14B__meta-llama_Llama-3.1-8B-Instruct__${D}" \
      --records "results/records/meta-llama_Llama-3.1-8B-Instruct__${D}.records.jsonl" \
      --features-dir "$HIDDEN_DIR" --pool last --backend torch
  done
fi

# ============ RQ4: zero-execution verifier (CPU) ============
if [[ "$STAGE" == "rq4" || "$STAGE" == "all" ]]; then
  for M in $ALL_MODELS; do
    MT=${M//\//_}
    for D in $DATA; do
      OOF="results/probes/${MT}__${MT}__${D}.last.oof.jsonl"
      [[ -f "$OOF" ]] && python rq4_apply.py --oof "$OOF" \
        --records "results/records/${MT}__${D}.records.jsonl"
    done
  done
fi

# ============ plots ============
if [[ "$STAGE" == "plot" || "$STAGE" == "all" ]]; then
  python plots.py --pool last
  python plots.py --pool codemean
fi
