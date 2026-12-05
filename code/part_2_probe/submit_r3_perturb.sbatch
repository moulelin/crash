#!/bin/bash
#SBATCH -J r3_perturb
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -t 3:00:00
#SBATCH -o slurm_logs/r3_perturb_%j.out
#
# Perturbation robustness sweep of the code-masked readout bias.
#   Defaults to Qwen3-8B/14B plus Llama-3.1-8B, LCB+CF, 4 conditions (base/labelperm/synonym/template).
#   To add 32B: sbatch --export=ALL,R3_MODELS="Qwen/Qwen3-32B",R3_XARGS="--device-map auto --batch-size 2" submit_r3_perturb.sbatch
set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/positions_perturb

MODELS="${R3_MODELS:-Qwen/Qwen3-8B Qwen/Qwen3-14B meta-llama/Llama-3.1-8B-Instruct}"
DATA="${R3_DATA:-lcb codeforces}"
XARGS="${R3_XARGS:-}"

echo "===== r3_perturb start $(date) models=[$MODELS] data=[$DATA] ====="
apptainer exec --nv \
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
    python3 extract_pofree_perturb.py --models $MODELS --data $DATA \
        --conditions base labelperm synonym template $XARGS"
RC=$?
echo "===== r3_perturb finished rc=$RC $(date) ====="
exit $RC
