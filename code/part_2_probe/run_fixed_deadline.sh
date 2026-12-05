#!/usr/bin/env bash
set -euo pipefail
cd ${REPO_ROOT}/code/part_2_probe
export HF_HOME=${HF_CACHE}
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export TRITON_CACHE_DIR=${TRITON_CACHE}
export TMPDIR=${SCRATCH_TMP}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR" results/relabel_stdio/nested
S[0]="meta-llama_Llama-3.3-70B-Instruct:lcb meta-llama_Llama-3.3-70B-Instruct:codeforces Qwen_Qwen3-14B:lcb Qwen_Qwen3-14B:codeforces"
S[1]="Qwen_Qwen3-32B:lcb Qwen_Qwen3-32B:codeforces Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces"
S[2]="Qwen_Qwen3-4B:lcb Qwen_Qwen3-4B:codeforces meta-llama_Llama-3.1-8B-Instruct:lcb meta-llama_Llama-3.1-8B-Instruct:codeforces Qwen_Qwen3-1.7B:lcb Qwen_Qwen3-1.7B:codeforces"
S[3]="Qwen_Qwen3-0.6B:lcb Qwen_Qwen3-0.6B:codeforces meta-llama_Llama-3.2-1B-Instruct:lcb meta-llama_Llama-3.2-1B-Instruct:codeforces meta-llama_Llama-3.2-3B-Instruct:lcb meta-llama_Llama-3.2-3B-Instruct:codeforces"
SHARD=${SHARD:?}
python3 refit_fixed_nested.py --backend torch --cells ${S[$SHARD]}
