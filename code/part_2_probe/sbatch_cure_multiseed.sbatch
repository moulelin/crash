#!/bin/bash
#SBATCH --job-name=cure_ms
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --array=1-4
#SBATCH --output=slurm_logs/cure_ms_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro

apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
  export HF_HOME=${HF_CACHE}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false
  python3 cure_sft.py --model Qwen/Qwen3-8B \
    --n-list 200 --conditions re,norel --n-eval 200 \
    --seed ${SLURM_ARRAY_TASK_ID} --eval-seed 0
"
