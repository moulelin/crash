#!/bin/bash
# Re-judge the BigCodeBench true_label of the Qwen family with the fixed sandbox.
#   - pure CPU, no code is regenerated and self-assessment is untouched (predicted_label is a blind diagnosis and does not depend on true_label)
#   - calls the existing relabel_bcb.py without modifying it
#   - solutions execute under bcb_exec, which has every BigCodeBench dependency, avoiding spurious RE from missing libraries
#   - relabel_bcb.py backs the original file up to *.prebugfix.bak automatically
#
# Usage:
#   bash relabel_qwen_bcb.sh --dry-run     # print the re-judged RE% only, writing nothing (look first)
#   bash relabel_qwen_bcb.sh               # re-judge and write back (with an automatic backup)
set -euo pipefail

export SANDBOX_PYTHON=${BCB_PYTHON}
PY=python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# The 6 models of the Qwen family (MT prefixes, matching results/records/<prefix>__bigcodebench.records.jsonl)
QWEN_MODELS=(
  Qwen_Qwen3-0.6B
  Qwen_Qwen3-1.7B
  Qwen_Qwen3-4B
  Qwen_Qwen3-8B
  Qwen_Qwen3-14B
  Qwen_Qwen3-32B
)

echo "execution interpreter (SANDBOX_PYTHON): $SANDBOX_PYTHON"
echo "models to re-judge: ${QWEN_MODELS[*]}"
"$PY" relabel_bcb.py --models "${QWEN_MODELS[@]}" --workers 16 "$@"
