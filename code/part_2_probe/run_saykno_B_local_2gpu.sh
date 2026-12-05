#!/usr/bin/env bash
# =====================================================================
# run_saykno_B_local_2gpu.sh   ***  NEEDS 2 GPUs  ***
#
# Local (no-SLURM) port of sbatch_saykno_B.sbatch.
#   run_cure_extras.sh on GPU 0,1:
#     Phase 1  Qwen3-32B fewshot (2 GPU)
#     Phase 2  cure_sft LoRA (exp 5, GPU0)  ||  transfer + MLP probe (exp 8+10, CPU)
#     Phase 3  bootstrap CI (exp 9, CPU)
#
# No SLURM header, no apptainer: activate the target venv first; the
# runner is called directly with `bash`. run_cure_extras.sh has [skip] logic, so
# a killed run resumes on re-run.
#
# Can run at the same time as run_saykno_A_local_4gpu.sh only if that one is
# using GPUs 0-3 and this box has more than 4; otherwise run them one after
# another (this uses GPU 0,1 by default -> would collide with A's family3).
# =====================================================================
set -uo pipefail

########################  CONFIG, edit these  ########################
REPO_DIR=${REPO_DIR:-${REPO_ROOT}/code/part_2_probe}
export HF_HOME=${HF_HOME:-$HOME/hf_cache}
GPUS=${GPUS:-0,1}
# Weights: internet box -> OFFLINE=0 (auto-download). OFFLINE=1 if already cached.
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

echo "########## saykno_B (2 GPU) start $(date) ##########"
echo "REPO_DIR=$REPO_DIR  HF_HOME=$HF_HOME  GPUS=$GPUS  OFFLINE=$OFFLINE"

CUDA_VISIBLE_DEVICES=$GPUS bash run_cure_extras.sh 2>&1 | tee slurm_logs/cure_extras_local_$$.log
RC=${PIPESTATUS[0]}

echo "########## saykno_B finished rc=$RC $(date) ##########"
exit $RC
