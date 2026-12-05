#!/bin/bash
#SBATCH --job-name=relabel_stdio
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-27%4
#SBATCH --output=slurm_logs/relabel_stdio_%A_%a.out

# One CPU-only array task per LCB/Codeforces records file.  There are currently
# 14 open models x 2 stdio datasets = 28 files.  If the file count changes,
# override the array range at submission, e.g.:
#   sbatch --array=0-31%4 --account=YOUR_CPU_ACCOUNT submit_relabel_stdio.sbatch
# The CPU partition may likewise be overridden with --partition=standard.

set -euo pipefail

WORK=${REPO_ROOT}/code/part_2_probe
RECORD_DIR="${RECORD_DIR:-$WORK/results/records}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK/results/relabel_stdio}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
EXTRA_ARGS=()
if [[ -n "${RELABEL_EXTRA_ARGS:-}" ]]; then
  # Intended for simple flags such as RELABEL_EXTRA_ARGS="--force".
  read -r -a EXTRA_ARGS <<< "$RELABEL_EXTRA_ARGS"
fi

cd "$WORK"
mkdir -p slurm_logs "$OUTPUT_DIR"

SIF=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro

mapfile -t FILES < <(
  find "$RECORD_DIR" -maxdepth 1 -type f \
    \( -name '*__lcb.records.jsonl' -o -name '*__codeforces.records.jsonl' \) \
    -print | sort
)

if (( ${#FILES[@]} == 0 )); then
  echo "No LCB/Codeforces records found under $RECORD_DIR" >&2
  exit 2
fi
if (( SLURM_ARRAY_TASK_ID >= ${#FILES[@]} )); then
  echo "Array index $SLURM_ARRAY_TASK_ID is out of range for ${#FILES[@]} files." >&2
  echo "Resubmit with --array=0-$((${#FILES[@]} - 1))%4" >&2
  exit 2
fi

INPUT_FILE="${FILES[$SLURM_ARRAY_TASK_ID]}"
echo "[$(date --iso-8601=seconds)] task=$SLURM_ARRAY_TASK_ID/${#FILES[@]} file=$INPUT_FILE workers=$WORKERS"

apptainer exec --overlay "$OVERLAY" "$SIF" env \
  RELABEL_CONTAINER_IMAGE="$SIF" \
  RELABEL_CONTAINER_OVERLAY="$OVERLAY" \
  python3 relabel_stdio.py \
    --file "$INPUT_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --workers "$WORKERS" \
    "${EXTRA_ARGS[@]}"

echo "[$(date --iso-8601=seconds)] completed $INPUT_FILE"
