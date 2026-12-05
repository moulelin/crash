#!/bin/bash
#SBATCH -J vb_p2
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 6:00:00
#SBATCH -o slurm_logs/vb_p2_%j.out
#
# Generic Phase-2 wrapper: execute P2_CMD inside the container.
#   sbatch --export=ALL,P2_CMD="python3 analysis_within_problem.py" submit_phase2.sbatch
# Override the GPU count, CPU count, and time limit on the sbatch command line (--gres=gpu:2 -c 24 -t 8:00:00).
# If some nodes in the cluster hit a multi-card CUDA launch failure, add --exclude to skip them.

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs

CMD="${P2_CMD:?P2_CMD is required}"
echo "===== vb_p2 start $(date) cmd=[$CMD] node=$(hostname) ====="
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
    $CMD"
RC=$?
echo "===== vb_p2 finished rc=$RC $(date) ====="
exit $RC
