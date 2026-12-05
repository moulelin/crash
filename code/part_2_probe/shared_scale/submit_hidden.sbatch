#!/bin/bash
#SBATCH --job-name=shared_hidden
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/shared_hidden_%j.out

# The matching prompt cache must already exist.  For 32B/70B override the GPU
# request (typically --gres=gpu:4); device_map=auto shards across visible GPUs.

set -euo pipefail

WORK=${REPO_ROOT}/code/part_2_probe
MANIFEST="${SHARED_MANIFEST:-$WORK/results/shared_scale/pool/shared_pool.jsonl}"
MODEL_INDEX="${SHARED_MODEL_INDEX:?set SHARED_MODEL_INDEX to an integer 0..9}"
PROMPT_DIR="${SHARED_PROMPT_DIR:-$WORK/results/shared_scale/prompts}"
BATCH_SIZE="${SHARED_BATCH_SIZE:-2}"
TOKEN_BUDGET="${SHARED_TOKEN_BUDGET:-24576}"
LAYER_STRIDE="${SHARED_LAYER_STRIDE:-1}"

cd "$WORK"
mkdir -p slurm_logs results/shared_scale/hidden

apptainer exec --nv \
  --overlay ${CONTAINER_OVERLAY}:ro \
  ${CONTAINER_SIF} \
  bash -c '
    set -euo pipefail
    cd "$1"
    export HF_HOME=${HF_CACHE}
    export TOKENIZERS_PARALLELISM=false
    export TMPDIR=${SCRATCH_TMP}
    mkdir -p "$TMPDIR"
    python3 shared_scale/extract_hidden.py \
      --model-index "$2" --manifest "$3" --prompt-dir "$4" \
      --batch-size "$5" --token-budget "$6" --layer-stride "$7"
  ' bash "$WORK" "$MODEL_INDEX" "$MANIFEST" "$PROMPT_DIR" \
    "$BATCH_SIZE" "$TOKEN_BUDGET" "$LAYER_STRIDE"

