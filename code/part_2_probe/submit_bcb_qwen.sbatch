#!/bin/bash
#SBATCH -J bcb_qwen
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00
#SBATCH -o slurm_logs/bcb_qwen_%j.out
#
# Full BigCodeBench flow, Qwen family, one job end to end: gen -> hidden -> probe per model.
# 1 GPU / 20 CPU. Resumable (existing artifacts of each stage are skipped, and gen resumes).
#
# Submit with:  sbatch submit_bcb_qwen.sbatch
# Smoke test first (strongly recommended, to calibrate speed and flush out library dependencies):
#         N=200 MODELS="Qwen/Qwen3-8B" sbatch submit_bcb_qwen.sbatch
# Only some models, or split into several jobs:
#         MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" sbatch submit_bcb_qwen.sbatch
#
# Note: all 6 models including 32B may take 20h+ on one card; if the partition wall clock is under 24h, split with MODELS above and submit each half.
# Note: if a library some BigCodeBench task needs is missing from the overlay, the import error counts as runtime_error (a spurious crash);
#       check the runtime_error share in records afterwards and filter dependencies if it is abnormally high.
set -u
cd ${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p logs
MODELS="${MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B}"
N="${N:-1140}"
POOL="${POOL:-last}"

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
    REC=results/records/\${MT}__bigcodebench.records.jsonl
    echo \"########## \$M / bigcodebench ##########\"

    echo \"---- [1/3] gen ----\"
    python3 gen_diag.py --model \"\$M\" --data bigcodebench --n $N --k 5 \
      --tp 1 --sandbox-workers 16

    echo \"---- [2/3] hidden ----\"
    if [[ -f \$HID/\${TAG}.info.json ]]; then
      echo \"[skip] hidden \$TAG\"
    else
      case \"\$M\" in
        *14B*|*32B*)
          python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID \
            --device-map auto --batch-size 2 --token-budget 16384 --layer-stride 2 ;;
        *)
          python3 extract_hidden.py --model \"\$M\" --records \"\$REC\" --out-dir \$HID \
            --batch-size 4 ;;
      esac
    fi

    echo \"---- [3/3] probe ----\"
    if [[ -f results/probes/\${TAG}.${POOL}.probe.json ]]; then
      echo \"[skip] probe \$TAG\"
    else
      python3 train_probes.py --tag \"\$TAG\" --records \"\$REC\" \
        --features-dir \$HID --pool ${POOL} --backend torch
    fi
  done
"
echo "DONE. *bigcodebench* artifacts are present under records/, hidden/, and probes/"
