#!/bin/bash
#SBATCH --job-name=nested_re
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gpus-per-node=4
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/nested_re_%j.out

# Recreate the ten main BigCodeBench nested fits and persist untouched OOF
# probabilities for prevalence-aware RE AUROC/AUPRC analysis.
set -euo pipefail
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/nested

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro

run_worker () {
  local gpu=$1
  shift
  apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
    set -e
    cd ${REPO_ROOT}/code/part_2_probe
    export CUDA_VISIBLE_DEVICES=$gpu
    export HF_HOME=${HF_CACHE}
    export TMPDIR=${SCRATCH_TMP}
    python3 nested_probes.py --backend torch --force --cells $*" \
    > "slurm_logs/nested_re_gpu${gpu}_${SLURM_JOB_ID}.log" 2>&1
}

run_worker 0 \
  Qwen_Qwen3-32B:bigcodebench \
  meta-llama_Llama-3.3-70B-Instruct:bigcodebench &
run_worker 1 \
  Qwen_Qwen3-14B:bigcodebench \
  Qwen_Qwen3-8B:bigcodebench &
run_worker 2 \
  Qwen_Qwen3-4B:bigcodebench \
  meta-llama_Llama-3.1-8B-Instruct:bigcodebench \
  Qwen_Qwen3-1.7B:bigcodebench &
run_worker 3 \
  Qwen_Qwen3-0.6B:bigcodebench \
  meta-llama_Llama-3.2-1B-Instruct:bigcodebench \
  meta-llama_Llama-3.2-3B-Instruct:bigcodebench &
wait

apptainer exec --overlay "$OVERLAY" "$SIF" \
  python3 bootstrap_nested_re.py --draws 10000
