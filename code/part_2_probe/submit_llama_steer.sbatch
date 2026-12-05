#!/bin/bash
#SBATCH -J llama_steer
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --gres=gpu:2
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/llama_steer_%j.out
#
# Batch catch-up: the Llama 1B/3B scale curve (gen/hidden/probe/scale) plus the Qwen3-8B steering test of the theory
# Submit with: sbatch submit_llama_steer.sbatch
# Each stage counts its own failures, so one failure never blocks the rest; a summary is printed at the end and the paper tables are refreshed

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

# 1) Llama 1B/3B generation (8B skips automatically; 70B is off by default and needs 4 cards plus BIG=1)
run_stage llama-gen    "bash run_llama_scale.sh gen"
# 2) hidden states, probe, and the three-point scale curve
run_stage llama-hidden "bash run_llama_scale.sh hidden"
run_stage llama-probe  "bash run_llama_scale.sh probe"
run_stage llama-scale  "bash run_llama_scale.sh scale"
# 3) rq4 over the newly added Llama oof (CPU, minutes)
run_stage llama-rq4    "bash run_rq2_rq4.sh rq4"
# 4) the steering causal test (Qwen3-8B, one card; the decisive experiment for the theory)
run_stage steer-lcb    "python3 steer_diag.py --model Qwen/Qwen3-8B --data lcb"
# 5) refresh the paper tables (read-only)
run_stage tables       "python3 ${PAPER_ROOT}/tables/make_tables.py"

echo
echo "================== summary =================="
if [[ -z "$FAILED" ]]; then
  echo "every stage succeeded"
else
  echo "failed stages:$FAILED  (the rest finished, see the log above)"
fi
