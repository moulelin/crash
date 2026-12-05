#!/bin/bash
# =====================================================================
# run_family3_probe_only.sh
# Rerun the family3 probe stage alone, when gen, hidden, and bootstrap are already done. That stage
# had crashed before (the single-class ValueError is now fixed in train_probes.py, and the container
# overlay had also dropped mid-run). This script reruns Stage 3 probe only and launches no background
# process, avoiding the squashfuse timeout. train_probes has [skip], so the finished 1B/lcb is passed over.
#   GPU 0,1 : run_family3_scale.sh probe   -> results/probes/allenai_OLMo-2-*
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
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

STAMP=$(date +%m%d_%H%M)
rm -f slurm_logs/DONE_probe_rc*
echo "===== family3 probe-only start $(date) ====="
SANDBOX_WORKERS=24 FAMILY=olmo2 bash run_family3_scale.sh probe > "slurm_logs/family3_probe_${STAMP}.log" 2>&1
RC=$?
echo "[probe] rc=$RC $(date)"
touch "slurm_logs/DONE_probe_rc${RC}"
echo "===== family3 probe-only finished rc=$RC $(date) ====="
