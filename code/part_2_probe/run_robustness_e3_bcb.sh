#!/usr/bin/env bash
# BigCodeBench extension for the best-of-n table.
# though it is the largest benchmark in the paper.  Its fixed-layer t2 OOF
# scores were never produced, so build them and rerun the selection analysis
# over all thirty cells.  Writes to new paths; the published two-benchmark
# artifacts are left untouched.
#
#   apptainer exec --nv \
#     --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_robustness_e3_bcb.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"
OOF=results/bon/fixed_t2_oof

echo "########## step 1: BigCodeBench fixed-layer t2 OOF ##########"
"$PY" fixed_layer_pass_probe.py --benchmarks bigcodebench --out-dir "$OOF" \
  || { echo "FAIL t2-oof"; exit 1; }

echo "########## step 2: best-of-n over all three benchmarks ##########"
"$PY" bestofn_exact.py --probe-dir "$OOF" \
  --benchmarks lcb codeforces bigcodebench \
  --out results/robustness/bestofn_all3.json || { echo "FAIL bon"; exit 1; }

echo "########## step 3: contrasts against random and log-probability ##########"
"$PY" rq_bon_vs_random.py --json results/robustness/bestofn_all3.json \
  --out results/robustness/bon_vs_random_all3.json || echo "FAIL contrasts"

echo "E3BCB DONE"
