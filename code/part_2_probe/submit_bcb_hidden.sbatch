#!/bin/bash
#SBATCH -J bcb_hidden
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 10:00:00
#SBATCH -o slurm_logs/bcb_hidden_%j.out
#
# Stage 2: HF forward pass for hidden states (BigCodeBench). Run submit_bcb_gen.sbatch first.
# Submit with:  sbatch submit_bcb_hidden.sbatch
#   to depend on gen:  sbatch --dependency=afterok:<gen_jobid> submit_bcb_hidden.sbatch
# Produces: ${SCRATCH_ROOT}/hidden/{model}__{model}__bigcodebench.*
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B}"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  export HF_HOME=${HF_CACHE}
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
  export TRITON_CACHE_DIR=${TRITON_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
  HID=${SCRATCH_ROOT}/hidden
  for M in $MODELS; do
    MT=\${M//\//_}
    TAG=\${MT}__\${MT}__bigcodebench
    REC=results/records/\${MT}__bigcodebench.records.jsonl
    if [[ -f \$HID/\${TAG}.info.json ]]; then echo \"[skip] hidden \$TAG\"; continue; fi
    echo \"========== hidden \$M / bigcodebench ==========\"
    case \"\$M\" in
      *14B*|*32B*)   # large models: whole model on one card with memory-saving settings
        python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID \
          --device-map auto --batch-size 2 --token-budget 16384 --layer-stride 2 ;;
      *)             # small models: one card, defaults, all layers
        python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID \
          --batch-size 4 ;;
    esac
  done
"
echo "DONE -> ${SCRATCH_ROOT}/hidden/*__bigcodebench.*"
