#!/bin/bash
#SBATCH -J e1_pos
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH -o slurm_logs/e1_pos_%j.out
#
# E1 position-resolved mechanism experiment. Defaults to a small-model check (Qwen3-0.6B); override with environment variables for large models:
#   sbatch --export=ALL,E1_MODELS="Qwen/Qwen3-8B" submit_e1_positions.sbatch
#   32B: E1_EXTRACT_ARGS="--layer-stride 2 --device-map auto --batch-size 2" plus more cards

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/positions

MODELS="${E1_MODELS:-Qwen/Qwen3-0.6B}"
DATA="${E1_DATA:-lcb codeforces}"
XARGS="${E1_EXTRACT_ARGS:-}"

echo "===== e1_pos start $(date) models=[$MODELS] data=[$DATA] ====="
apptainer exec --nv \
  --overlay ${CONTAINER_OVERLAY}:ro \
  ${CONTAINER_SIF} \
  bash -c "set -e
    cd ${REPO_ROOT}/code/part_2_probe
    export HF_HOME=${HF_CACHE}
    export CC=/usr/bin/gcc
    export CXX=/usr/bin/g++
    export TRITON_CACHE_DIR=${TRITON_CACHE}
    export TMPDIR=${SCRATCH_TMP}
    export TOKENIZERS_PARALLELISM=false
    mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
    EXTRACT_ARGS=\"$XARGS\" bash run_e1_positions.sh \"$MODELS\" \"$DATA\" all"
RC=$?
echo "===== e1_pos finished rc=$RC $(date) ====="
exit $RC
