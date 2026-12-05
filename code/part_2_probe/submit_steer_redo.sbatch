#!/bin/bash
#SBATCH -J steer_redo
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 8:00:00
#SBATCH -o slurm_logs/steer_redo_%j.out
#
# Redo of the steering causal test (Qwen3-8B, lcb + codeforces).
# The original alphas were so strong they smashed generation (unparsed=1.00); this sweeps sub-1 values finely over several layers.
# Submit with: sbatch submit_steer_redo.sbatch
# 8B fits on one card; the two datasets count failures independently, so one crashing does not affect the other.

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p logs

run_stage() {  # run_stage <name> <command...>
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
         mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
         $*"; then
    echo "========== [$(date '+%F %T')] OK    $name =========="
  else
    echo "========== [$(date '+%F %T')] FAIL  $name (continuing) =========="
    FAILED="${FAILED:-} $name"
  fi
}

FAILED=""

run_stage steer-lcb  "bash run_steer_redo.sh Qwen/Qwen3-8B lcb"
run_stage steer-cf   "bash run_steer_redo.sh Qwen/Qwen3-8B codeforces"

echo
echo "================== summary =================="
if [[ -z "$FAILED" ]]; then
  echo "all succeeded -> results/steering/Qwen_Qwen3-8B__Qwen_Qwen3-8B__{lcb,codeforces}.steer.json"
else
  echo "failed:$FAILED"
fi
