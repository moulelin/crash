#!/bin/bash
#SBATCH --job-name=saykno_A
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --time=48:00:00
#SBATCH --output=slurm_logs/saykno_A_%j.out
# Supplementary experiments, job A (a whole 4-card node in one packet, to cut queueing):
#   GPU 0,1  the full third-family pipeline (gen/hidden/probe; OLMo-2 by default,
#            since Gemma-3 is blocked by the HF license gate, rerun with FAMILY=gemma3 once the license is accepted)
#   GPU 2,3  elicitation battery: elicit_diag plus fewshot
# Resumable: both runners have [skip] logic, so a timeout kill just needs a resubmit.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro
ENVS="export HF_HOME=${HF_CACHE};
      export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1;
      export TOKENIZERS_PARALLELISM=false;"

# ---- elicit starts immediately (GPU 2,3), independent of the Gemma weights ----
apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
  $ENVS export CUDA_VISIBLE_DEVICES=2,3;
  bash run_elicit.sh" > slurm_logs/elicit_${SLURM_JOB_ID}.log 2>&1 &
ELICIT_PID=$!

# ---- the third family starts only once its weights finish downloading (backgrounded on the login node, with ALL_DONE as the completion marker) ----
DL_LOG=${SCRATCH_ROOT}/family3_download.log
for i in $(seq 1 720); do   # wait up to 12h
  grep -q ALL_DONE "$DL_LOG" 2>/dev/null && break
  sleep 60
done
if grep -q ALL_DONE "$DL_LOG" 2>/dev/null; then
  apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
    $ENVS export CUDA_VISIBLE_DEVICES=0,1;
    SANDBOX_WORKERS=24 FAMILY=${FAMILY:-olmo2} bash run_family3_scale.sh all" \
    > slurm_logs/family3_${SLURM_JOB_ID}.log 2>&1
  GEMMA_RC=$?
else
  echo "[!] third-family weights did not finish downloading, skipping the family3 pipeline this time (just resubmit)"
  GEMMA_RC=99
fi

wait "$ELICIT_PID"
ELICIT_RC=$?
echo "gemma_rc=$GEMMA_RC elicit_rc=$ELICIT_RC"
exit $(( GEMMA_RC == 0 && ELICIT_RC == 0 ? 0 : 1 ))
