#!/bin/bash
#SBATCH --job-name=cross_hidden
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/cross_hidden_%j.out

# Match the reader in the cross-author Say/Know control: Qwen3-8B both
# verbalizes and supplies hidden states for the same Llama-3.1-8B code.
set -euo pipefail
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro
HIDDEN=${SCRATCH_ROOT}/hidden

for data in lcb codeforces; do
  apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
    set -e
    cd ${REPO_ROOT}/code/part_2_probe
    export HF_HOME=${HF_CACHE}
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python3 extract_hidden.py \
      --model Qwen/Qwen3-8B \
      --records results/records/meta-llama_Llama-3.1-8B-Instruct__${data}.records.jsonl \
      --out-dir $HIDDEN --batch-size 4 --token-budget 32768"
done
