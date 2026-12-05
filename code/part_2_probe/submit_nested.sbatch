#!/bin/bash
#SBATCH -J nested_probe
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --gres=gpu:4
#SBATCH -t 12:00:00
#SBATCH -o slurm_logs/nested_%j.out
#
# Nested layer-selection robustness control: 30 main cells split
# across the node's 4 GPUs; each worker checkpoints per cell so reruns resume.

set -u
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/nested

QW="Qwen_Qwen3-0.6B Qwen_Qwen3-1.7B Qwen_Qwen3-4B Qwen_Qwen3-8B Qwen_Qwen3-14B Qwen_Qwen3-32B"
LL="meta-llama_Llama-3.2-1B-Instruct meta-llama_Llama-3.2-3B-Instruct meta-llama_Llama-3.1-8B-Instruct meta-llama_Llama-3.3-70B-Instruct"

# 4 buckets, heaviest (70B, 32B) isolated
C0=""; C1=""; C2=""; C3=""
for d in lcb codeforces bigcodebench; do
  C0="$C0 meta-llama_Llama-3.3-70B-Instruct:$d"
  C1="$C1 Qwen_Qwen3-32B:$d Qwen_Qwen3-14B:$d"
  C2="$C2 Qwen_Qwen3-8B:$d Qwen_Qwen3-4B:$d meta-llama_Llama-3.1-8B-Instruct:$d"
  C3="$C3 Qwen_Qwen3-0.6B:$d Qwen_Qwen3-1.7B:$d meta-llama_Llama-3.2-1B-Instruct:$d meta-llama_Llama-3.2-3B-Instruct:$d"
done

echo "===== nested start $(date) ====="
run_worker () {
  local gpu=$1; shift
  apptainer exec --nv \
    --overlay ${CONTAINER_OVERLAY}:ro \
    ${CONTAINER_SIF} \
    bash -c "set -e
      cd ${REPO_ROOT}/code/part_2_probe
      export CUDA_VISIBLE_DEVICES=$gpu
      export HF_HOME=${HF_CACHE}
      export TMPDIR=${SCRATCH_TMP}
      export TOKENIZERS_PARALLELISM=false
      python3 nested_probes.py --backend torch --cells $*" \
    > slurm_logs/nested_worker_gpu${gpu}.log 2>&1
}

run_worker 0 $C0 &
run_worker 1 $C1 &
run_worker 2 $C2 &
run_worker 3 $C3 &
wait
echo "===== nested finished $(date) ====="
ls -la results/nested/ | tail -n +2 | wc -l
