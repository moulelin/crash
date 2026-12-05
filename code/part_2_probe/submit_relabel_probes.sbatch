#!/bin/bash
#SBATCH --job-name=relabel_probe
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/relabel_probe_%j.out

# Refit adaptive and fully nested probes on corrected LCB/Codeforces labels.
# Submit with an afterok dependency on the relabel array.
set -euo pipefail
cd ${REPO_ROOT}/code/part_2_probe
mkdir -p slurm_logs results/relabel_stdio/probes results/relabel_stdio/nested

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro
HIDDEN=${SCRATCH_ROOT}/hidden

C0="meta-llama_Llama-3.3-70B-Instruct:lcb meta-llama_Llama-3.3-70B-Instruct:codeforces Qwen_Qwen3-14B:lcb Qwen_Qwen3-14B:codeforces allenai_OLMo-2-0325-32B-Instruct:lcb allenai_OLMo-2-0325-32B-Instruct:codeforces"
C1="Qwen_Qwen3-32B:lcb Qwen_Qwen3-32B:codeforces Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces allenai_OLMo-2-1124-13B-Instruct:lcb allenai_OLMo-2-1124-13B-Instruct:codeforces"
C2="Qwen_Qwen3-4B:lcb Qwen_Qwen3-4B:codeforces meta-llama_Llama-3.1-8B-Instruct:lcb meta-llama_Llama-3.1-8B-Instruct:codeforces Qwen_Qwen3-1.7B:lcb Qwen_Qwen3-1.7B:codeforces allenai_OLMo-2-1124-7B-Instruct:lcb allenai_OLMo-2-1124-7B-Instruct:codeforces"
C3="Qwen_Qwen3-0.6B:lcb Qwen_Qwen3-0.6B:codeforces meta-llama_Llama-3.2-1B-Instruct:lcb meta-llama_Llama-3.2-1B-Instruct:codeforces meta-llama_Llama-3.2-3B-Instruct:lcb meta-llama_Llama-3.2-3B-Instruct:codeforces allenai_OLMo-2-0425-1B-Instruct:lcb allenai_OLMo-2-0425-1B-Instruct:codeforces"

run_worker () {
  local gpu=$1
  shift
  local cells="$*"
  apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
    set -euo pipefail
    cd ${REPO_ROOT}/code/part_2_probe
    export CUDA_VISIBLE_DEVICES=$gpu
    export HF_HOME=${HF_CACHE}
    export TMPDIR=${SCRATCH_TMP}
    for cell in $cells; do
      model=\${cell%%:*}
      data=\${cell##*:}
      tag=\${model}__\${model}__\${data}
      python3 train_probes.py \
        --tag \"\$tag\" \
        --records \"results/relabel_stdio/\${model}__\${data}.records.jsonl\" \
        --features-dir $HIDDEN --out-dir results/relabel_stdio/probes \
        --pool last --backend torch
      python3 nested_probes.py --backend torch --force \
        --cells \"\${model}:\${data}\" \
        --features-dir $HIDDEN \
        --record-dir results/relabel_stdio \
        --probe-dir results/relabel_stdio/probes \
        --out-dir results/relabel_stdio/nested
    done" > "slurm_logs/relabel_probe_gpu${gpu}_${SLURM_JOB_ID}.log" 2>&1
}

run_worker 0 $C0 &
run_worker 1 $C1 &
run_worker 2 $C2 &
run_worker 3 $C3 &
wait

apptainer exec --overlay "$OVERLAY" "$SIF" bash -c '
  set -e
  cd ${REPO_ROOT}/code/part_2_probe
  python3 bootstrap_nested_re.py results/relabel_stdio/nested/*.nested_oof.jsonl \
    --draws 10000 --output results/relabel_stdio/nested/nested_re_ci.json
  python3 bestofn_exact.py \
    --record-dir results/relabel_stdio \
    --probe-dir results/relabel_stdio/probes \
    --out results/bon/bestofn_exact_relabel.json'
