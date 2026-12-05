#!/bin/bash
# =====================================================================
# run_saykno_2gpu.sh  (interactive 2x H100 driver)
#
# Run the supplementary experiments back to back (all resume via [skip], so just rerun this script after a crash):
#   1) run_elicit.sh          -> tab_elicit  (elicit battery + fewshot 0.6B-14B)
#   2) run_cure_extras.sh     -> 32B fewshot + tab_cure + tab_transfer + bootstrap CI
#   3) run_family3_scale.sh   -> tab_family3 (OLMo-2 1B/7B/13B/32B, the longest, so it goes last)
#
# Usage (inside the apptainer container):  bash run_saykno_2gpu.sh
# Launching from outside:
#   nohup apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} \
#     bash <absolute path of this script> > slurm_logs/chain_2gpu.log 2>&1 &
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
rm -f slurm_logs/DONE_elicit_rc* slurm_logs/DONE_cure_rc* slurm_logs/DONE_family3_rc*
echo "===== saykno 2GPU chain start $(date) ====="

echo "[chain] 1/3 elicit -> slurm_logs/elicit_${STAMP}.log"
bash run_elicit.sh > "slurm_logs/elicit_${STAMP}.log" 2>&1
RC1=$?
echo "[chain] elicit rc=$RC1 $(date)"
touch "slurm_logs/DONE_elicit_rc${RC1}"

echo "[chain] 2/3 cure_extras -> slurm_logs/cure_extras_${STAMP}.log"
bash run_cure_extras.sh > "slurm_logs/cure_extras_${STAMP}.log" 2>&1
RC2=$?
echo "[chain] cure_extras rc=$RC2 $(date)"
touch "slurm_logs/DONE_cure_rc${RC2}"

echo "[chain] 3/3 family3 (olmo2) -> slurm_logs/family3_${STAMP}.log"
SANDBOX_WORKERS=24 FAMILY=olmo2 bash run_family3_scale.sh all > "slurm_logs/family3_${STAMP}.log" 2>&1
RC3=$?
echo "[chain] family3 rc=$RC3 $(date)"
touch "slurm_logs/DONE_family3_rc${RC3}"

echo "===== chain finished rc=${RC1}/${RC2}/${RC3} $(date) ====="
