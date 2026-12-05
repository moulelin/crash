#!/usr/bin/env bash
# Reduced-scope nested (fold-external) layer selection for the
# emission-position analysis on the series the mechanism section actually
# argues from, the six Qwen3 checkpoints on LiveCodeBench.  Six processes share
# the one GPU; each fit is a small matmul, so the card is launch-bound and
# concurrency recovers most of the throughput.
#
#   apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_robustness_e5_qwen_lcb.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"
mkdir -p logs
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3

for M in Qwen_Qwen3-0.6B Qwen_Qwen3-1.7B Qwen_Qwen3-4B \
         Qwen_Qwen3-8B Qwen_Qwen3-14B Qwen_Qwen3-32B; do
  "$PY" rq_positions_nested.py --backend torch --tags "${M}__${M}__lcb" \
    > "logs/e5_${M}.log" 2>&1 &
done
wait
echo "E5 DONE: $(ls results/robustness/positions_nested/*.pos_nested.json 2>/dev/null | wc -l) cells"
