#!/bin/bash
#SBATCH -J bcb_llama70
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --gres=gpu:4
#SBATCH -t 18:00:00
#SBATCH -o slurm_logs/bcb_llama70_%j.out
#
# Full BigCodeBench flow, Llama-3.3-70B, 4 cards. gen=tp4, hidden=device-map auto (4-card pipeline), probe=torch.
# Submit with:  sbatch submit_bcb_llama_70b.sbatch
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
M="${M:-meta-llama/Llama-3.3-70B-Instruct}"
N="${N:-1140}"
POOL="${POOL:-last}"
GPU_MEM="${GPU_MEM:-0.90}"
MAXLEN="${MAXLEN:-16384}"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  export HF_HOME=${HF_CACHE}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # Llama is gated, so force the local cache and stay offline
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
  export TRITON_CACHE_DIR=${TRITON_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  export OMP_NUM_THREADS=40 OPENBLAS_NUM_THREADS=40 MKL_NUM_THREADS=40
  mkdir -p \$TRITON_CACHE_DIR \$TMPDIR
  HID=${SCRATCH_ROOT}/hidden
  M=$M
  MT=\${M//\//_}
  TAG=\${MT}__\${MT}__bigcodebench
  REC=results/records/\${MT}__bigcodebench.records.jsonl

  echo \"---- [1/3] gen (tp=4) ----\"
  python3 gen_diag.py --model \"\$M\" --data bigcodebench --n $N --k 5 \
    --tp 4 --gpu-mem $GPU_MEM --max-model-len $MAXLEN --sandbox-workers 32

  echo \"---- [2/3] hidden (device-map auto, 4 cards) ----\"
  if [[ -f \$HID/\${TAG}.info.json ]]; then echo \"[skip] hidden \$TAG\";
  else python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID \
    --device-map auto --batch-size 1 --token-budget 16384 --layer-stride 2; fi

  echo \"---- [3/3] probe ----\"
  if [[ -f results/probes/\${TAG}.${POOL}.probe.json ]]; then echo \"[skip] probe \$TAG\";
  else python3 train_probes.py --tag \"\$TAG\" --records \"\$REC\" \
    --features-dir \$HID --pool ${POOL} --backend torch; fi
"
echo "DONE (llama-70b / bigcodebench)"
