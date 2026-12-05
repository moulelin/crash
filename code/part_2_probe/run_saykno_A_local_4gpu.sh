#!/usr/bin/env bash
# =====================================================================
# run_saykno_A_local_4gpu.sh   ***  NEEDS 4 GPUs  ***
#
# Local (no-SLURM) port of sbatch_saykno_A.sbatch for a 4-GPU machine.
# Two pipelines run in PARALLEL, exactly like the SLURM job:
#   GPU 0,1 : run_family3_scale.sh all   (third-family gen/hidden/probe, exp 3)
#   GPU 2,3 : run_elicit.sh              (elicitation battery: elicit_diag + fewshot, exp 1+2)
#
# Differences vs the SLURM job (all cluster-specific stuff removed):
#   - no SLURM header, no apptainer/overlay: activate the target venv first
#     FIRST, and the sub-runners are called directly with `bash`.
#   - the "wait 12h for family3_download.log ALL_DONE" loop is dropped; that was
#     a login-node background download. Here the OLMo-2 weights just come
#     from HF_HOME (OFFLINE=1) or auto-download (OFFLINE=0, default).
#
# The sub-runners have [skip] logic, so a killed run just resumes on re-run.
# =====================================================================
set -uo pipefail

########################  CONFIG, edit these  ########################
REPO_DIR=${REPO_DIR:-${REPO_ROOT}/code/part_2_probe}
export HF_HOME=${HF_HOME:-$HOME/hf_cache}   # model weights live / download here
GPUS_FAMILY3=${GPUS_FAMILY3:-0,1}           # family3 pipeline
GPUS_ELICIT=${GPUS_ELICIT:-2,3}             # elicitation battery
FAMILY=${FAMILY:-olmo2}                     # olmo2 = NOT license-gated;
                                            # gemma3 needs HF license acceptance
SANDBOX_WORKERS=${SANDBOX_WORKERS:-24}
# Weights: on a box with internet leave OFFLINE=0 (auto-download on first use).
# Set OFFLINE=1 only if all needed models are already in HF_HOME.
OFFLINE=${OFFLINE:-0}
#######################################################################

cd "$REPO_DIR" || { echo "REPO_DIR not found: $REPO_DIR"; exit 1; }
mkdir -p slurm_logs
export TOKENIZERS_PARALLELISM=false
if [ "$OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
else
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE 2>/dev/null || true
fi

echo "########## saykno_A (4 GPU) start $(date) ##########"
echo "REPO_DIR=$REPO_DIR  HF_HOME=$HF_HOME  FAMILY=$FAMILY  OFFLINE=$OFFLINE"
echo "family3 -> GPU $GPUS_FAMILY3   |   elicit -> GPU $GPUS_ELICIT"

# ---- elicit on GPU 2,3 (background; no weight dependency) ----
CUDA_VISIBLE_DEVICES=$GPUS_ELICIT bash run_elicit.sh \
    > slurm_logs/elicit_local_$$.log 2>&1 &
ELICIT_PID=$!
echo "[A] elicit started on GPU $GPUS_ELICIT (pid $ELICIT_PID) -> slurm_logs/elicit_local_$$.log"

# ---- family3 on GPU 0,1 (foreground; streamed to terminal + log) ----
echo "[A] family3 ($FAMILY) starting on GPU $GPUS_FAMILY3 ..."
CUDA_VISIBLE_DEVICES=$GPUS_FAMILY3 SANDBOX_WORKERS=$SANDBOX_WORKERS FAMILY=$FAMILY \
    bash run_family3_scale.sh all 2>&1 | tee slurm_logs/family3_local_$$.log
FAM_RC=${PIPESTATUS[0]}
echo "[A] family3 done rc=$FAM_RC"

wait "$ELICIT_PID"; ELICIT_RC=$?
echo "[A] elicit done rc=$ELICIT_RC (see slurm_logs/elicit_local_$$.log)"

echo "########## saykno_A finished: family3_rc=$FAM_RC elicit_rc=$ELICIT_RC $(date) ##########"
exit $(( FAM_RC == 0 && ELICIT_RC == 0 ? 0 : 1 ))
