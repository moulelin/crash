#!/bin/bash
#SBATCH -J llama70b
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --gres=gpu:4
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/llama70b_%j.out
#
# The 4th point of the Llama-3.3-70B scale curve (1B/3B/8B are done, this is the missing large one).
# Submit with: sbatch submit_llama_70b.sbatch
# Each stage counts failures independently and one failure never blocks the rest; gen resumes, so a mid-run crash picks up where it left off.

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
    echo "========== [$(date '+%F %T')] FAIL  $name (continuing with later stages) =========="
    FAILED="${FAILED:-} $name"
  fi
}

FAILED=""

run_stage gen-70b    "bash run_llama_70b_4gpu.sh gen"
run_stage hidden-70b "bash run_llama_70b_4gpu.sh hidden"
run_stage probe-70b  "bash run_llama_70b_4gpu.sh probe"
run_stage scale-70b  "bash run_llama_70b_4gpu.sh scale"
run_stage rq4-70b    "bash run_llama_70b_4gpu.sh rq4"
# refresh the paper tables (read-only)
run_stage tables     "python3 ${PAPER_ROOT}/tables/make_tables.py"

echo
echo "================== summary =================="
if [[ -z "$FAILED" ]]; then
  echo "every stage succeeded (four-point Llama curve -> results/figures/scale_summary.last.llama.md)"
else
  echo "failed stages:$FAILED  (the rest finished, see the log above)"
fi
