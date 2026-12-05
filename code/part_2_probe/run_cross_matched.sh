#!/usr/bin/env bash
set -euo pipefail
cd ${REPO_ROOT}/code/part_2_probe
export HF_HOME=${HF_CACHE}
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export TRITON_CACHE_DIR=${TRITON_CACHE}
export TMPDIR=${SCRATCH_TMP}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" results/relabel_stdio/cross_probes
DATA=${DATA:?set DATA=lcb or codeforces}
READER=Qwen_Qwen3-8B
AUTHOR=meta-llama_Llama-3.1-8B-Instruct
TAG=${READER}__${AUTHOR}__${DATA}
python3 train_probes.py --backend torch --pool last --tasks t1 --fast-problemonly \
  --tag "$TAG" \
  --records "results/relabel_stdio/cross_records/${TAG}.records.jsonl" \
  --features-dir ${SCRATCH_ROOT}/hidden \
  --out-dir results/relabel_stdio/cross_probes
