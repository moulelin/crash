#!/bin/bash
#SBATCH -J llama70b
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/llama70b_%j.out
#
# Llama-3.3-70B catch-up: the 4th point of the scale curve (gen -> hidden -> probe -> scale -> rq4 -> refresh tables)
# Submit with: sbatch submit_llama70b_4gpu.sbatch
# 4 H100 cards: the 70B bf16 weights are about 140GB, so tp=4 puts about 35GB on each card with ample KV cache and none of
#   the downscaling run_llama_70b_2gpu.sh needs; it simply takes the BIG=1 path of run_llama_scale.sh.
# When the weights are already in the HF cache, set HF_HUB_OFFLINE=1 to sidestep the 401 GatedRepoError.
# If it reports missing cache files, set OFFLINE below to 0 and make sure the HF token is valid.
# The 1B/3B/8B artifacts are complete for every stage and the script skips them automatically, filling in 70B only.

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p logs

OFFLINE=1

run_stage() {  # run_stage <name> <command...>
  local name=$1; shift
  echo "========== [$(date '+%F %T')] START $name =========="
  if apptainer exec --nv \
       --overlay ${CONTAINER_OVERLAY}:ro \
       ${CONTAINER_SIF} \
       bash -c "set -e
         cd ${REPO_ROOT}/code/part_2_probe
         export HF_HOME=${HF_CACHE}
         export HF_HUB_OFFLINE=$OFFLINE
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

# 1) 70B generation: tp=4, 450 problems x k=5 x 2 datasets (small-model records are complete and skip automatically)
run_stage 70b-gen    "BIG=1 bash run_llama_scale.sh gen"
# 2) hidden states: device-map auto over 4 cards, 80 layers at stride 2
run_stage 70b-hidden "BIG=1 bash run_llama_scale.sh hidden"
# 3) probe (torch backend)
run_stage 70b-probe  "BIG=1 bash run_llama_scale.sh probe"
# 4) the four-point Llama scale curve (renamed automatically, never overwriting the Qwen version)
run_stage 70b-scale  "BIG=1 bash run_llama_scale.sh scale"
# 5) rq4 over the newly added oof (CPU, minutes)
run_stage 70b-rq4    "bash run_rq2_rq4.sh rq4"
# 6) refresh the paper tables (read-only)
run_stage tables     "python3 ${PAPER_ROOT}/tables/make_tables.py"

echo
echo "================== summary =================="
if [[ -z "$FAILED" ]]; then
  echo "every stage succeeded: the four-point Llama curve is in results/figures/scale_summary.last.llama.md"
else
  echo "failed stages:$FAILED  (the rest finished, see the log above)"
fi
