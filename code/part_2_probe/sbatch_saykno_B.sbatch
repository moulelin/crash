#!/bin/bash
#SBATCH --job-name=saykno_B
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=2
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/saykno_B_%j.out
# Supplementary experiments, job B (2 cards):
#   Phase 1  Qwen3-32B fewshot (both cards)
#   Phase 2  cure_sft LoRA cure (GPU0) || transfer + MLP probe (CPU)
#   Phase 3  bootstrap CI (CPU)
# Resumable: the runner has [skip] logic, so just resubmit.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro

apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
  export HF_HOME=${HF_CACHE};
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1;
  export TOKENIZERS_PARALLELISM=false;
  export CUDA_VISIBLE_DEVICES=0,1;
  bash run_cure_extras.sh"
