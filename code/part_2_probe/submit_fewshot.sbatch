zh#!/bin/bash
#SBATCH -J fewshot_diag
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 6:00:00
#SBATCH -o slurm_logs/fewshot_%j.out
#
# few-shot prior reweighting (the second half of \pending in 6-theory.tex). Qwen3-8B, lcb + codeforces.
# Prepend k RE-labelled examples to the prompt and see whether verbal RE recall is lifted by the prior; the wa condition is the control.
# 8B fits on one card; the two datasets count failures independently, so one crashing does not affect the other.
# Submit with: sbatch submit_fewshot.sbatch
set -u
PROJ=${REPO_ROOT}/code/part_2_probe
cd "$PROJ"
mkdir -p logs

run_stage() {  # run_stage <name> <command...>
  local name=$1; shift
  echo "========== [$(date '+%F %T')] START $name =========="
  if apptainer exec --nv \
       --overlay ${CONTAINER_OVERLAY}:ro \
       ${CONTAINER_SIF} \
       bash -c "set -e
         cd $PROJ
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
run_stage fewshot-lcb "python3 fewshot_diag.py --model Qwen/Qwen3-8B --data lcb        --shots 2,4,8 --conditions re,wa --n-eval 200"
run_stage fewshot-cf  "python3 fewshot_diag.py --model Qwen/Qwen3-8B --data codeforces --shots 2,4,8 --conditions re,wa --n-eval 200"

echo
echo "================== summary =================="
if [[ -z "$FAILED" ]]; then
  echo "all succeeded -> results/fewshot/Qwen_Qwen3-8B__Qwen_Qwen3-8B__{lcb,codeforces}.fewshot.json"
else
  echo "failed:$FAILED"
fi
