#!/bin/bash
#SBATCH -J vb_smoke
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gres=gpu:1
#SBATCH -t 6:00:00
#SBATCH -o slurm_logs/vb_smoke_%j.out
#
# VB (Verbalization Bottleneck) small-model check: the five-arm repair_cs plus the cross-domain idk_pipeline.
# To use a larger model: sbatch --export=ALL,VB_MODEL="Qwen/Qwen3-8B" submit_vb_smoke.sbatch
#   (repair for 8B needs the E1 positions artifacts first; lcb already has them)

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/repair_cs results/idk

M="${VB_MODEL:-Qwen/Qwen3-0.6B}"
D="${VB_DATA:-lcb}"
N_IDK="${VB_N_IDK:-1200}"

echo "===== vb_smoke start $(date) model=$M data=$D ====="
FAILED=""
run_stage() {
  local name=$1; shift
  echo "========== [$(date '+%F %T')] START $name =========="
  if apptainer exec --nv \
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
         $*"; then
    echo "========== [$(date '+%F %T')] OK    $name =========="
  else
    echo "========== [$(date '+%F %T')] FAIL  $name (continuing) =========="
    FAILED="$FAILED $name"
  fi
}

run_stage repair_cs "python3 repair_cs.py --model '$M' --data '$D' --sandbox-workers 24"
run_stage idk      "python3 idk_pipeline.py --model '$M' --n $N_IDK"

echo "===== vb_smoke finished $(date) failed=[${FAILED}] ====="
[ -z "$FAILED" ]
