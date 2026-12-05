#!/bin/bash
#SBATCH -J cf_alloc
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/cf_alloc_%j.out
#
# Codeforces budget-alloc (Qwen3-8B), full set, alloc-rounds=3. 1 GPU / 20 CPU inside the container.
# Submit with:  sbatch submit_cf_alloc.sbatch
# (for a quick 40-problem trial:  MAXP=40 sbatch submit_cf_alloc.sbatch)
#
# Note: repair_loop sets HF_HUB_OFFLINE=1 by default, while Codeforces is pulled through datasets streaming.
#   On a compute node with no external network and no cache, it will fail at the codeforces loading step.
#   If that happens, paste the error and switch data_loaders to the local cache (streaming=False).

set -u
WORK=${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}
MAXP="${MAXP:-0}"           # full set by default (0 = every problem); for a smoke test: MAXP=40 sbatch ...
TAG=Qwen_Qwen3-8B__Qwen_Qwen3-8B__codeforces
mkdir -p "$WORK/logs"

echo "========== [$(date '+%F %T')] CF budget-alloc START (MAXP=$MAXP) =========="

apptainer exec --nv \
    --overlay "${OVERLAY}:ro" \
    "$SIF" \
    bash -c "
      set -e
      cd $WORK
      export HF_HOME=${HF_CACHE}
      export CC=/usr/bin/gcc
      export CXX=/usr/bin/g++
      export TRITON_CACHE_DIR=${TRITON_CACHE}
      export TMPDIR=${SCRATCH_TMP}
      mkdir -p \$TRITON_CACHE_DIR \$TMPDIR

      DATA=codeforces MAXP=$MAXP bash run_repair_qwen.sh --budget-alloc --alloc-rounds 3
      echo '----- alloc_analyze -----'
      python3 alloc_analyze.py --tag $TAG
    "

echo "========== [$(date '+%F %T')] CF budget-alloc DONE =========="
echo "results: $WORK/results/repair/${TAG}.budget_alloc.json"
echo "per candidate: $WORK/results/repair/${TAG}.alloc_percand.json"
