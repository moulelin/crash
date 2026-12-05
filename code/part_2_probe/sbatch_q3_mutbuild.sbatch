#!/bin/bash
#SBATCH -J q3_mutbuild
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
# Semantic-pair control, stage A, on a CPU node: execute the mutants away from the GPU node so sandbox timing is not
# perturbed by other work there. Submit from code/part_2_probe:  sbatch sbatch_q3_mutbuild.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"   # optional virtualenv
source ../../env.sh
MODEL=${MODEL:-Qwen/Qwen3-8B}
DATA=${DATA:-lcb}
STEM="${MODEL//\//_}__${DATA}"
python mut_build.py --records "results/records/${STEM}.records.jsonl" --data "$DATA" \
  --tokenizer "$MODEL" --n-bases "${N_BASES:-200}" --workers 16
