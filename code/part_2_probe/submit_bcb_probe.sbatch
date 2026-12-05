#!/bin/bash
#SBATCH -J bcb_probe
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 6:00:00
#SBATCH -o slurm_logs/bcb_probe_%j.out
#
# Stage 3: linear probe plus baselines (BigCodeBench). Run gen and hidden first.
# This step computes the numbers behind the other tables (probe RE, verbal RE, surface, shuffle, all inside probe.json).
# Submit with:  sbatch submit_bcb_probe.sbatch
#   to depend on hidden:  sbatch --dependency=afterok:<hidden_jobid> submit_bcb_probe.sbatch
# Produces: results/probes/{model}__{model}__bigcodebench.last.probe.json
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B}"
POOL="${POOL:-last}"
BACKEND="${BACKEND:-torch}"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  export HF_HOME=${HF_CACHE}
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
  export TRITON_CACHE_DIR=${TRITON_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  export OMP_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20
  mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
  HID=${SCRATCH_ROOT}/hidden
  for M in $MODELS; do
    MT=\${M//\//_}
    TAG=\${MT}__\${MT}__bigcodebench
    OUT=results/probes/\${TAG}.${POOL}.probe.json
    if [[ -f \$OUT ]]; then echo \"[skip] probe \$TAG\"; continue; fi
    echo \"========== probe \$M / bigcodebench ==========\"
    python3 train_probes.py --tag \"\$TAG\" \
      --records results/records/\${MT}__bigcodebench.records.jsonl \
      --features-dir \$HID --pool ${POOL} --backend ${BACKEND}
  done
"
echo "DONE -> results/probes/*__bigcodebench.${POOL}.probe.json"
