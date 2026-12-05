#!/bin/bash
#SBATCH -J floor70b
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/floor70b_%j.out
#
# Generate the remaining problem-only ("floor") tensor for Llama-3.3-70B.
# bf16 does not fit on the single card of the interactive session, so this asks
# for two and pipelines with device_map auto.  Only the per-problem forward pass
# runs here, roughly 1.7k short prompts, so a short walltime is enough.
#
#   sbatch submit_robustness_floor_70b.sbatch
set -u
DIR=${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p "$DIR/logs"

apptainer exec --nv --overlay "${OV}:ro" -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
  set -u
  cd $DIR
  export HF_HOME=${HF_CACHE}
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 extract_problemonly.py --model meta-llama/Llama-3.3-70B-Instruct \
    --batch-size 2 --device-map auto || { echo 'FAIL floor-70b'; exit 1; }

  CELLS=''
  for D in lcb codeforces bigcodebench; do
    CELLS=\"\$CELLS meta-llama_Llama-3.3-70B-Instruct:\$D\"
  done
  python3 rq_baseline_re_auc.py --cells \$CELLS --controls floor \
    --out-dir results/robustness/floor_re_auc --n-boot 10000 || echo 'FAIL floor-auc-70b'
  echo 'FLOOR70B DONE'
"
