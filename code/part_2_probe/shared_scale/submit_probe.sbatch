#!/bin/bash
#SBATCH --job-name=shared_probe
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/shared_probe_%j.out

set -euo pipefail

WORK=${REPO_ROOT}/code/part_2_probe
MANIFEST="${SHARED_MANIFEST:-$WORK/results/shared_scale/pool/shared_pool.jsonl}"
MODEL_INDEX="${SHARED_MODEL_INDEX:?set SHARED_MODEL_INDEX to an integer 0..9}"

cd "$WORK"
mkdir -p slurm_logs results/shared_scale/nested

apptainer exec --nv \
  --overlay ${CONTAINER_OVERLAY}:ro \
  ${CONTAINER_SIF} \
  bash -c '
    set -euo pipefail
    cd "$1"
    export TOKENIZERS_PARALLELISM=false
    export TMPDIR=${SCRATCH_TMP}
    mkdir -p "$TMPDIR"
    python3 shared_scale/nested_probe.py \
      --model-index "$2" --manifest "$3" --backend torch --torch-device cuda
  ' bash "$WORK" "$MODEL_INDEX" "$MANIFEST"

