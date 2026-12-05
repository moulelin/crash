#!/bin/bash
#SBATCH -J posnest
#SBATCH --partition=YOUR_SLURM_PARTITION
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --gres=gpu:4
#SBATCH -t 08:00:00
#SBATCH -o slurm_logs/posnest_%j.out
#
# Nested layer selection for the emission-position analysis.
# The inner scan is every layer x 4 inner folds x 5 outer folds x 3 positions,
# which is about six minutes per position on one card, so the twenty cells are
# split across the node's four GPUs instead of run in sequence.
#
#   sbatch submit_robustness_positions_nested.sbatch
set -u
DIR=${REPO_ROOT}/code/part_2_probe
SIF=${CONTAINER_SIF}
OV=${CONTAINER_OVERLAY}
mkdir -p "$DIR/logs"

TAGS=$(ls ${SCRATCH_ROOT}/positions/*.positions.info.json \
       | xargs -n1 basename | sed 's/\.positions\.info\.json//' | sort)
N=$(echo "$TAGS" | wc -l)
echo "$N tags over 4 GPUs"

for G in 0 1 2 3; do
  SHARD=$(echo "$TAGS" | awk -v g=$G 'NR % 4 == g')
  [ -z "$SHARD" ] && continue
  echo "GPU $G: $(echo $SHARD | wc -w) tags"
  CUDA_VISIBLE_DEVICES=$G apptainer exec --nv --overlay "${OV}:ro" \
    -B ${SCRATCH_ROOT}:${SCRATCH_ROOT} "$SIF" bash -c "
      cd $DIR
      python3 rq_positions_nested.py --backend torch --tags $SHARD
    " > "$DIR/logs/posnest_gpu${G}_${SLURM_JOB_ID}.log" 2>&1 &
done
wait
echo "POSNEST DONE: $(ls $DIR/results/robustness/positions_nested/*.pos_nested.json 2>/dev/null | wc -l) cells"
