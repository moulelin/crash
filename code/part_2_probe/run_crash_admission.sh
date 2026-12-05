#!/bin/bash
# RQ4 \pending{crash-targeted sandbox admission curves from RE probe scores}.
# Order the sandbox queue by the t1 probe's runtime_error probability p_RE and compute the execution-budget vs crash-recall curve.
# Pure CPU: reuses the stored hidden states (${SCRATCH_ROOT}/.../saykno/hidden) and results/probes/*.probe.json,
#         never rerunning generation, sandbox, or hidden-state extraction. Every tag finishes in a few minutes.
#
# Needs numpy/sklearn/scipy, so run it inside the container (base and train-env are both missing or broken right now):
#   apptainer exec --overlay ${CONTAINER_OVERLAY}:ro \
#     ${CONTAINER_SIF} bash run_crash_admission.sh
# Or enter the container first (apptainer shell ...) and then run bash run_crash_admission.sh
#
# For a single tag: TAGS=Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb bash run_crash_admission.sh
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"

# By default it walks every tag that has a probe.json (self and cross); TAGS overrides this with a space-separated list
if [ -n "${TAGS:-}" ]; then
  TAGLIST=$TAGS
else
  TAGLIST=$(for pj in results/probes/*.last.probe.json; do basename "$pj" .last.probe.json; done)
fi

FAILED=""
for tag in $TAGLIST; do
  rec=$(echo "$tag" | awk -F'__' '{print $2"__"$3}')   # records = authormodel__dataset
  recfile="results/records/${rec}.records.jsonl"
  if [ ! -f "$recfile" ]; then echo "skip $tag (no $recfile)"; continue; fi
  echo "========== crash_admission: $tag =========="
  "$PY" crash_admission.py --tag "$tag" --records "$recfile" || FAILED="$FAILED $tag"
done

echo
echo "================== summary =================="
[ -z "$FAILED" ] && echo "all succeeded -> results/rq4/*.last.crash_admission.json" || echo "failed:$FAILED"