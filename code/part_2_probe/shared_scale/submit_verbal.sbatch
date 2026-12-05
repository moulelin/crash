#!/bin/bash
#SBATCH --job-name=shared_verbal
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/shared_verbal_%j.out

# Submit one target model at a time.  CLI resource flags override the defaults:
#   sbatch --export=ALL,SHARED_MODEL_INDEX=3 shared_scale/submit_verbal.sbatch
#   sbatch --gres=gpu:4 --export=ALL,SHARED_MODEL_INDEX=9,SHARED_TP=4 \
#     shared_scale/submit_verbal.sbatch

set -euo pipefail

WORK=${REPO_ROOT}/code/part_2_probe
MANIFEST="${SHARED_MANIFEST:-$WORK/results/shared_scale/pool/shared_pool.jsonl}"
MODEL_INDEX="${SHARED_MODEL_INDEX:?set SHARED_MODEL_INDEX to an integer 0..9}"
TP="${SHARED_TP:-1}"
PROMPT_DIR="${SHARED_PROMPT_DIR:-$WORK/results/shared_scale/prompts}"

cd "$WORK"
mkdir -p slurm_logs "$PROMPT_DIR" results/shared_scale/verbal

CONTAINER=${CONTAINER_SIF}
OVERLAY=${CONTAINER_OVERLAY}:ro

apptainer exec --nv --overlay "$OVERLAY" "$CONTAINER" bash -c '
  set -euo pipefail
  cd "$1"
  export HF_HOME=${HF_CACHE}
  export TOKENIZERS_PARALLELISM=false
  export TRITON_CACHE_DIR=${TRITON_CACHE}
  export TMPDIR=${SCRATCH_TMP}
  mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
  cache=$(python3 - "$2" "$3" <<"PY"
from pathlib import Path
import sys
from shared_scale import common as C
print(C.prompt_cache_paths(C.model_spec(int(sys.argv[1]), None)["tag"], sys.argv[2])[0])
PY
)
  if [[ ! -f "$cache" ]]; then
    python3 shared_scale/prepare_prompts.py \
      --model-index "$2" --manifest "$4" --out-dir "$3"
  fi
  python3 shared_scale/run_verbal.py \
    --model-index "$2" --manifest "$4" --prompt-dir "$3" --tp "$5"
' bash "$WORK" "$MODEL_INDEX" "$PROMPT_DIR" "$MANIFEST" "$TP"

