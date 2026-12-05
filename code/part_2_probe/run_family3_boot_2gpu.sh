#!/bin/bash
# =====================================================================
# run_family3_boot_2gpu.sh
# Replaces the remaining stages of the old chain: family3 (OLMo-2, two cards) runs in parallel with the bootstrap CI (CPU),
# so the GPU no longer idles waiting on bootstrap. Both are idempotent with [skip] logic, so just rerun this script after a crash.
#   GPU 0,1 : run_family3_scale.sh all   -> tab_family3
#   CPU     : bootstrap_ci.py --B 2000   -> the appendix CIs
# =====================================================================
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p slurm_logs
# (site-specific shell profile sourcing removed)

export HF_HOME=${HF_CACHE}
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TRITON_CACHE_DIR=${TRITON_CACHE}
export TMPDIR=${SCRATCH_TMP}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1

STAMP=$(date +%m%d_%H%M)
rm -f slurm_logs/DONE_family3_rc* slurm_logs/DONE_boot_rc*
echo "===== family3+boot start $(date) ====="

# ---- bootstrap CI on CPU (background, parallel) ----
( OMP_NUM_THREADS=16 python3 bootstrap_ci.py --B 2000 > "slurm_logs/bootstrap_${STAMP}.log" 2>&1; \
  touch "slurm_logs/DONE_boot_rc$?" ) &
BOOT_PID=$!
echo "[fb] bootstrap on CPU pid $BOOT_PID -> slurm_logs/bootstrap_${STAMP}.log"

# ---- family3 OLMo-2 on both GPUs (foreground) ----
echo "[fb] family3 (olmo2) -> slurm_logs/family3_${STAMP}.log"
SANDBOX_WORKERS=24 FAMILY=olmo2 bash run_family3_scale.sh all > "slurm_logs/family3_${STAMP}.log" 2>&1
RC3=$?
echo "[fb] family3 rc=$RC3 $(date)"
touch "slurm_logs/DONE_family3_rc${RC3}"

wait "$BOOT_PID" 2>/dev/null; RCB=$?
echo "[fb] bootstrap rc=$RCB $(date)"
echo "===== family3+boot finished family3=$RC3 boot=$RCB $(date) ====="
