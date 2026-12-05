#!/usr/bin/env bash
# Deadline runner: corrected-label nested evaluation for the 20 paper-critical
# Qwen/Llama LCB+Codeforces cells. Assumes execution inside the required
# Apptainer container. Uses 3 outer / 2 inner grouped folds.

set -euo pipefail
WORK=${REPO_ROOT}/code/part_2_probe
HIDDEN=${SCRATCH_ROOT}/hidden
cd "$WORK"

export HF_HOME=${HF_CACHE}
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TRITON_CACHE_DIR=${TRITON_CACHE}
export TMPDIR=${SCRATCH_TMP}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" results/relabel_stdio/nested

MAIN_SHARDS[0]="meta-llama_Llama-3.3-70B-Instruct:lcb meta-llama_Llama-3.3-70B-Instruct:codeforces Qwen_Qwen3-14B:lcb Qwen_Qwen3-14B:codeforces"
MAIN_SHARDS[1]="Qwen_Qwen3-32B:lcb Qwen_Qwen3-32B:codeforces Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces"
MAIN_SHARDS[2]="Qwen_Qwen3-4B:lcb Qwen_Qwen3-4B:codeforces meta-llama_Llama-3.1-8B-Instruct:lcb meta-llama_Llama-3.1-8B-Instruct:codeforces Qwen_Qwen3-1.7B:lcb Qwen_Qwen3-1.7B:codeforces"
MAIN_SHARDS[3]="Qwen_Qwen3-0.6B:lcb Qwen_Qwen3-0.6B:codeforces meta-llama_Llama-3.2-1B-Instruct:lcb meta-llama_Llama-3.2-1B-Instruct:codeforces meta-llama_Llama-3.2-3B-Instruct:lcb meta-llama_Llama-3.2-3B-Instruct:codeforces"

SHARD=${SHARD:?set SHARD to 0, 1, 2, or 3}
[[ "$SHARD" =~ ^[0-3]$ ]] || { echo "invalid SHARD=$SHARD" >&2; exit 2; }

for cell in ${MAIN_SHARDS[$SHARD]}; do
  model=${cell%%:*}
  data=${cell##*:}
  tag=${model}__${model}__${data}
  out="results/relabel_stdio/nested/${tag}.last.nested.json"
  oof="results/relabel_stdio/nested/${tag}.last.nested_oof.jsonl"
  if [[ -s "$out" && -s "$oof" ]] && \
     python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); raise SystemExit(0 if (x.get("outer_folds"),x.get("inner_folds"))==(3,2) else 1)' "$out"; then
    echo "[$(date --iso-8601=seconds)] skip complete 3x2 cell=$cell"
    continue
  fi
  echo "[$(date --iso-8601=seconds)] nested-3x2 cell=$cell"
  python3 nested_probes.py --backend torch --force \
    --folds 3 --inner-folds 2 --cells "$cell" \
    --features-dir "$HIDDEN" --record-dir results/relabel_stdio \
    --probe-dir results/relabel_stdio/probes \
    --out-dir results/relabel_stdio/nested
done

echo "[$(date --iso-8601=seconds)] shard $SHARD complete"
