#!/bin/bash
#SBATCH -J bcb_gen
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/bcb_gen_%j.out
#
# Stage 1 (motivation data): gen, sandbox (5 classes), and verbal self-diagnosis on BigCodeBench.
# Produces results/records/{model}__bigcodebench.records.jsonl, which everything downstream depends on.
# Submit with:  sbatch submit_bcb_gen.sbatch
#   only some models:  MODELS="Qwen/Qwen3-8B Qwen/Qwen3-32B" sbatch submit_bcb_gen.sbatch
#   fewer problems for a quick check:  N=200 sbatch submit_bcb_gen.sbatch
# Note: gen_diag resumes (existing samples are skipped), so a crash or timeout can simply be resubmitted.
# Note: if a library some BigCodeBench task needs is missing from the overlay, the import error counts as runtime_error (a spurious crash),
#   so check whether the runtime_error share in records is abnormally high afterwards, and filter dependencies if needed.
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B}"
N="${N:-1140}"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  export HF_HOME=${HF_CACHE}
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
  export TRITON_CACHE_DIR=${TRITON_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
  for M in $MODELS; do
    echo \"========== gen \$M / bigcodebench (N=$N) ==========\"
    python3 gen_diag.py --model \"\$M\" --data bigcodebench --n $N --k 5 \
      --tp 1 --sandbox-workers 16
  done
"
echo "DONE -> results/records/*__bigcodebench.records.jsonl"
