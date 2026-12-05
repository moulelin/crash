#!/bin/bash
#SBATCH --job-name=relabel_probe_1g
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=10:00:00
#SBATCH --array=0-3%4
#SBATCH --output=slurm_logs/relabel_probe_1g_%A_%a.out

set -euo pipefail
WORK=${REPO_ROOT}/code/part_2_probe
cd "$WORK"
mkdir -p slurm_logs results/relabel_stdio/probes results/relabel_stdio/nested

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro
HIDDEN=${SCRATCH_ROOT}/hidden

CELL_GROUPS[0]="meta-llama_Llama-3.3-70B-Instruct:lcb meta-llama_Llama-3.3-70B-Instruct:codeforces Qwen_Qwen3-14B:lcb Qwen_Qwen3-14B:codeforces allenai_OLMo-2-0325-32B-Instruct:lcb allenai_OLMo-2-0325-32B-Instruct:codeforces"
CELL_GROUPS[1]="Qwen_Qwen3-32B:lcb Qwen_Qwen3-32B:codeforces Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces allenai_OLMo-2-1124-13B-Instruct:lcb allenai_OLMo-2-1124-13B-Instruct:codeforces"
CELL_GROUPS[2]="Qwen_Qwen3-4B:lcb Qwen_Qwen3-4B:codeforces meta-llama_Llama-3.1-8B-Instruct:lcb meta-llama_Llama-3.1-8B-Instruct:codeforces Qwen_Qwen3-1.7B:lcb Qwen_Qwen3-1.7B:codeforces allenai_OLMo-2-1124-7B-Instruct:lcb allenai_OLMo-2-1124-7B-Instruct:codeforces"
CELL_GROUPS[3]="Qwen_Qwen3-0.6B:lcb Qwen_Qwen3-0.6B:codeforces meta-llama_Llama-3.2-1B-Instruct:lcb meta-llama_Llama-3.2-1B-Instruct:codeforces meta-llama_Llama-3.2-3B-Instruct:lcb meta-llama_Llama-3.2-3B-Instruct:codeforces allenai_OLMo-2-0425-1B-Instruct:lcb allenai_OLMo-2-0425-1B-Instruct:codeforces"

apptainer exec --nv --overlay "$OVERLAY" "$SIF" bash -c "
  set -euo pipefail
  cd $WORK
  export HF_HOME=${HF_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  for cell in ${CELL_GROUPS[$SLURM_ARRAY_TASK_ID]}; do
    model=\${cell%%:*}; data=\${cell##*:}; tag=\${model}__\${model}__\${data}
    python3 train_probes.py --tag \"\$tag\" \
      --records \"results/relabel_stdio/\${model}__\${data}.records.jsonl\" \
      --features-dir $HIDDEN --out-dir results/relabel_stdio/probes --pool last --backend torch
    python3 nested_probes.py --backend torch --force --cells \"\${model}:\${data}\" \
      --features-dir $HIDDEN --record-dir results/relabel_stdio \
      --probe-dir results/relabel_stdio/probes --out-dir results/relabel_stdio/nested
  done"
