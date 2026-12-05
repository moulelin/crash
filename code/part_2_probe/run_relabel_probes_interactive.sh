#!/usr/bin/env bash
# Run corrected-label adaptive + nested probes on one interactive GPU.
# This script assumes the user has already entered the mandatory Apptainer
# container. Set SHARDS="0" (or another subset) to resume one shard only.

set -euo pipefail

WORK=${REPO_ROOT}/code/part_2_probe
HIDDEN=${SCRATCH_ROOT}/hidden
cd "$WORK"

export HF_HOME=${HF_CACHE}
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TRITON_CACHE_DIR=${TRITON_CACHE}
export TMPDIR=${SCRATCH_TMP}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" \
  results/relabel_stdio/probes results/relabel_stdio/nested results/bon slurm_logs

if [[ ! -f /.singularity.d/runscript && ! -d /.singularity.d ]]; then
  echo "ERROR: enter the required Apptainer container before running this script." >&2
  exit 2
fi

CELL_SHARDS[0]="meta-llama_Llama-3.3-70B-Instruct:lcb meta-llama_Llama-3.3-70B-Instruct:codeforces Qwen_Qwen3-14B:lcb Qwen_Qwen3-14B:codeforces allenai_OLMo-2-0325-32B-Instruct:lcb allenai_OLMo-2-0325-32B-Instruct:codeforces"
CELL_SHARDS[1]="Qwen_Qwen3-32B:lcb Qwen_Qwen3-32B:codeforces Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces allenai_OLMo-2-1124-13B-Instruct:lcb allenai_OLMo-2-1124-13B-Instruct:codeforces"
CELL_SHARDS[2]="Qwen_Qwen3-4B:lcb Qwen_Qwen3-4B:codeforces meta-llama_Llama-3.1-8B-Instruct:lcb meta-llama_Llama-3.1-8B-Instruct:codeforces Qwen_Qwen3-1.7B:lcb Qwen_Qwen3-1.7B:codeforces allenai_OLMo-2-1124-7B-Instruct:lcb allenai_OLMo-2-1124-7B-Instruct:codeforces"
CELL_SHARDS[3]="Qwen_Qwen3-0.6B:lcb Qwen_Qwen3-0.6B:codeforces meta-llama_Llama-3.2-1B-Instruct:lcb meta-llama_Llama-3.2-1B-Instruct:codeforces meta-llama_Llama-3.2-3B-Instruct:lcb meta-llama_Llama-3.2-3B-Instruct:codeforces allenai_OLMo-2-0425-1B-Instruct:lcb allenai_OLMo-2-0425-1B-Instruct:codeforces"

SHARDS="${SHARDS:-0 1 2 3}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
for shard in $SHARDS; do
  if [[ ! "$shard" =~ ^[0-3]$ ]]; then
    echo "ERROR: invalid shard '$shard'; expected a subset of 0 1 2 3." >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] starting shard $shard"
  for cell in ${CELL_SHARDS[$shard]}; do
    model=${cell%%:*}
    data=${cell##*:}
    tag=${model}__${model}__${data}
    probe_out="results/relabel_stdio/probes/${tag}.last.probe.json"
    nested_out="results/relabel_stdio/nested/${tag}.last.nested.json"
    oof_out="results/relabel_stdio/nested/${tag}.last.nested_oof.jsonl"
    if [[ "$SKIP_EXISTING" == "1" && -s "$probe_out" && \
          -s "$nested_out" && -s "$oof_out" ]]; then
      echo "[$(date --iso-8601=seconds)] skip complete cell=$cell"
      continue
    fi
    echo "[$(date --iso-8601=seconds)] cell=$cell"
    python3 train_probes.py \
      --tag "$tag" \
      --records "results/relabel_stdio/${model}__${data}.records.jsonl" \
      --features-dir "$HIDDEN" \
      --out-dir results/relabel_stdio/probes \
      --pool last --backend torch
    python3 nested_probes.py --backend torch --force \
      --cells "${model}:${data}" \
      --features-dir "$HIDDEN" \
      --record-dir results/relabel_stdio \
      --probe-dir results/relabel_stdio/probes \
      --out-dir results/relabel_stdio/nested
  done
done

# Aggregate only after a complete all-shard run. For a partial/resumed shard,
# run again with SHARDS="0 1 2 3"; completed adaptive files are inexpensive to
# overwrite, and nested output is explicitly regenerated.
if [[ "$SHARDS" == "0 1 2 3" ]]; then
  python3 bootstrap_nested_re.py results/relabel_stdio/nested/*.nested_oof.jsonl \
    --draws 10000 --output results/relabel_stdio/nested/nested_re_ci.json
  python3 bestofn_exact.py \
    --record-dir results/relabel_stdio \
    --probe-dir results/relabel_stdio/probes \
    --out results/bon/bestofn_exact_relabel.json
fi

echo "[$(date --iso-8601=seconds)] requested shards complete: $SHARDS"
