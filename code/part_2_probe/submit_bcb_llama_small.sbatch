#!/bin/bash
#SBATCH -J bcb_llama_s
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/bcb_llama_s_%j.out
#
# Full BigCodeBench flow, small Llama models (1B/3B/8B), one card, gen->hidden->probe per model.
# Submit with:  sbatch submit_bcb_llama_small.sbatch
# (70B goes on 4 cards separately: sbatch submit_bcb_llama_70b.sbatch)
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
MODELS="${MODELS:-meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct}"
N="${N:-1140}"
POOL="${POOL:-last}"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  export HF_HOME=${HF_CACHE}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # Llama is gated, so force the local cache and stay offline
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
    REC=results/records/\${MT}__bigcodebench.records.jsonl
    echo \"########## \$M / bigcodebench ##########\"

    echo \"---- [1/3] gen ----\"
    python3 gen_diag.py --model \"\$M\" --data bigcodebench --n $N --k 5 \
      --tp 1 --sandbox-workers 16

    echo \"---- [2/3] hidden ----\"
    if [[ -f \$HID/\${TAG}.info.json ]]; then echo \"[skip] hidden \$TAG\";
    else python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID --batch-size 4; fi

    echo \"---- [3/3] probe ----\"
    if [[ -f results/probes/\${TAG}.${POOL}.probe.json ]]; then echo \"[skip] probe \$TAG\";
    else python3 train_probes.py --tag \"\$TAG\" --records \"\$REC\" \
      --features-dir \$HID --pool ${POOL} --backend torch; fi
  done
"
echo "DONE (llama small / bigcodebench)"
