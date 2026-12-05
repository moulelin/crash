#!/usr/bin/env bash
# Sharded local execution instead of SLURM.
# The nested scan is every layer x 4 inner folds x 5 outer folds x 3 positions,
# and each fit is a tiny matmul, so the card is launch-overhead bound rather
# than compute bound.  Running four shards concurrently on the one GPU
# therefore gets most of the throughput a four-GPU node would have given.
#
#   apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_robustness_e5_shards.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"
SHARDS="${SHARDS:-4}"
POSDIR=${SCRATCH_ROOT}/positions
mkdir -p logs

TAGS=$(ls $POSDIR/*.positions.info.json | xargs -n1 basename \
       | sed 's/\.positions\.info\.json//' | sort)
echo "$(echo "$TAGS" | wc -l) tags over $SHARDS shards on one GPU"

# Each shard keeps its own copy of a position tensor, so cap the thread pools;
# eighteen cores shared by four processes thrash otherwise.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

for S in $(seq 0 $((SHARDS - 1))); do
  SHARD=$(echo "$TAGS" | awk -v s=$S -v n=$SHARDS 'NR % n == s')
  [ -z "$SHARD" ] && continue
  echo "shard $S: $(echo $SHARD | wc -w) tags"
  "$PY" rq_positions_nested.py --backend torch --tags $SHARD \
    > "logs/e5_shard${S}.log" 2>&1 &
done
wait
echo "E5 DONE: $(ls results/robustness/positions_nested/*.pos_nested.json 2>/dev/null | wc -l) cells"
