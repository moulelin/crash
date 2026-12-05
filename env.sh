# Edit these paths for your machine, then:  source env.sh
# Every script finds its paths through these variables, so nothing runs until they are exported.

export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PAPER_ROOT="${PAPER_ROOT:-$REPO_ROOT/paper_out}"        # output of make_tab_* and the figure scripts
export SCRATCH_ROOT="${SCRATCH_ROOT:-$REPO_ROOT/scratch}"      # hidden states, 0.5-3 GB per model and benchmark
export SCRATCH_TMP="${SCRATCH_TMP:-/tmp/$USER}"
export HF_CACHE="${HF_CACHE:-$HOME/hf_cache}"
export HF_HOME="$HF_CACHE"
export TRITON_CACHE="${TRITON_CACHE:-$SCRATCH_ROOT/triton_cache}"
export TRITON_CACHE_DIR="$TRITON_CACHE"
export TMPDIR="$SCRATCH_TMP"

# Only needed when sbatch_* / submit_* run inside an Apptainer container
export CONTAINER_SIF="${CONTAINER_SIF:-}"
export CONTAINER_OVERLAY="${CONTAINER_OVERLAY:-}"

# Set this when the BigCodeBench test dependencies live in a separate interpreter; otherwise the current python is used
export BCB_PYTHON="${BCB_PYTHON:-$(command -v python3)}"

# Llama and Gemma are gated checkpoints and need a token
# export HF_TOKEN=hf_xxx

mkdir -p "$PAPER_ROOT/tables" "$PAPER_ROOT/images" "$SCRATCH_ROOT/hidden" "$SCRATCH_TMP" "$TRITON_CACHE" "$HF_CACHE"
