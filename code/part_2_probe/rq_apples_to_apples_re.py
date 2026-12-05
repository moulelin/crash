"""Like-for-like runtime-error AUROC/F1 from already stored predictions.

This is a scoring-only analysis: it performs no inference and fits no model.
For every generator--benchmark cell, the nested probe and free verbal report
are evaluated on the identical sample set; native forced-prefix scores are
also evaluated where their artifacts were retained. LCB/Codeforces use
corrected labels and BigCodeBench its unchanged labels. AUROC uses an RE score;
F1 uses each method's five-way categorical decision reduced to RE versus
non-RE.
"""

import os
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


HERE = Path(__file__).resolve().parent
POSITIONS = Path(os.path.expandvars("${SCRATCH_ROOT}/positions"))
OUT = HERE / "results" / "robustness" / "apples_to_apples_re.json"

MODELS = [
    "Qwen_Qwen3-0.6B",
    "Qwen_Qwen3-1.7B",
    "Qwen_Qwen3-4B",
    "Qwen_Qwen3-8B",
    "Qwen_Qwen3-14B",
    "Qwen_Qwen3-32B",
    "meta-llama_Llama-3.2-1B-Instruct",
    "meta-llama_Llama-3.2-3B-Instruct",
    "meta-llama_Llama-3.1-8B-Instruct",
    "meta-llama_Llama-3.3-70B-Instruct",
]
BENCHMARKS = ["lcb", "codeforces", "bigcodebench"]
METHODS = ["probe", "native", "verbal"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def softmax(x):
    z = x - np.max(x, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


def verbal_re_score(row):
    confidence = row.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 100:
        confidence = 50.0
    confidence = confidence / 100.0
    return confidence if row["predicted_label"] == "runtime_error" else 1.0 - confidence


def metrics(y, score, decision):
    return {
        "auroc": float(roc_auc_score(y, score)),
        "f1": float(f1_score(y, decision, zero_division=0)),
    }


def cell(model, benchmark):
    tag = f"{model}__{model}__{benchmark}"
    if benchmark == "bigcodebench":
        # BigCodeBench labels were unaffected by the suite-precedence fix.
        oof_path = (HERE / "results" / "nested" /
                    f"{tag}.last.nested_oof.jsonl")
        record_path = (HERE / "results" / "records" /
                       f"{model}__{benchmark}.records.jsonl")
    else:
        oof_path = (HERE / "results" / "relabel_stdio" / "nested" /
                    f"{tag}.last.nested_oof.jsonl")
        record_path = (HERE / "results" / "relabel_stdio" /
                       f"{model}__{benchmark}.records.jsonl")
    stem = POSITIONS / tag
    meta_path = Path(f"{stem}.positions.meta.jsonl")
    info_path = Path(f"{stem}.positions.info.json")
    logits_path = Path(f"{stem}.saylogits.f32.npy")

    oof = read_jsonl(oof_path)
    records = {r["sample_id"]: r for r in read_jsonl(record_path)}
    ids = [r["sample_id"] for r in oof]
    missing = [sid for sid in ids if sid not in records]
    if missing:
        raise ValueError(f"{tag}: {len(missing)} samples missing from stored outputs")

    y = np.asarray([r["true_label"] == "runtime_error" for r in oof], dtype=int)
    probe_score = np.asarray(
        [r["probabilities"]["runtime_error"] for r in oof], dtype=float)
    probe_decision = np.asarray(
        [r["predicted_label"] == "runtime_error" for r in oof], dtype=int)
    verbal_rows = [records[sid] for sid in ids]
    verbal_score = np.asarray([verbal_re_score(r) for r in verbal_rows])
    verbal_decision = np.asarray(
        [r["predicted_label"] == "runtime_error" for r in verbal_rows], dtype=int)

    native_metrics = None
    if meta_path.exists() and info_path.exists() and logits_path.exists():
        position_meta = read_jsonl(meta_path)
        position_index = {r["sample_id"]: i for i, r in enumerate(position_meta)}
        missing_positions = [sid for sid in ids if sid not in position_index]
        if missing_positions:
            raise ValueError(
                f"{tag}: {len(missing_positions)} rows missing forced-label scores")
        info = json.load(open(info_path, encoding="utf-8"))
        logits = np.load(logits_path, mmap_mode="r")
        labels = info["labels"]
        re_index = labels.index("runtime_error")
        # saylogits[:, 0, :] is the first forced label position. Restrict to
        # the exact nested-OOF rows, preserving their order.
        idx = np.asarray([position_index[sid] for sid in ids])
        native_logits = np.asarray(logits[idx, 0, :], dtype=np.float64)
        finite = np.isfinite(native_logits).all(axis=1)
        if not finite.all():
            raise ValueError(f"{tag}: {(~finite).sum()} non-finite native-score rows")
        native_prob = softmax(native_logits)
        native_score = native_prob[:, re_index]
        native_decision = native_prob.argmax(axis=1) == re_index
        native_metrics = metrics(y, native_score, native_decision)

    return {
        "model": model,
        "benchmark": benchmark,
        "n": len(y),
        "n_runtime_error": int(y.sum()),
        "protocol": {
            "sample_set": str(oof_path.relative_to(HERE)),
            "labels": ("original unit-test adjudication (unaffected by fix)"
                       if benchmark == "bigcodebench" else
                       "corrected five-way sandbox adjudication"),
            "auroc_target": "runtime_error versus all other labels",
            "f1_decision": "five-way categorical argmax/report reduced to RE versus non-RE",
            "native_position": "first forced label token (saylogits[:,0,:])",
            "verbal_score": "confidence if report=RE, else 1-confidence",
        },
        "metrics": {
            "probe": metrics(y, probe_score, probe_decision),
            "native": native_metrics,
            "verbal": metrics(y, verbal_score, verbal_decision),
        },
    }


def summary(cells):
    out = {}
    for benchmark in BENCHMARKS:
        subset = [c for c in cells if c["benchmark"] == benchmark]
        out[benchmark] = {}
        for method in METHODS:
            out[benchmark][method] = {}
            for metric in ("auroc", "f1"):
                values = np.asarray([c["metrics"][method][metric] for c in subset
                                     if c["metrics"][method] is not None])
                if not len(values):
                    out[benchmark][method][metric] = None
                    continue
                out[benchmark][method][metric] = {
                    "median": float(np.median(values)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
    return out


def main():
    cells = [cell(model, benchmark)
             for model in MODELS for benchmark in BENCHMARKS]
    result = {
        "analysis": "stored-output rescoring only; no inference or fitting",
        "n_cells": len(cells),
        "cells": cells,
        "summary_across_models": summary(cells),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    for benchmark in BENCHMARKS:
        print(benchmark)
        for method in METHODS:
            s = result["summary_across_models"][benchmark][method]
            if s["auroc"] is None:
                print(f"  {method:7s} unavailable in retained artifacts")
            else:
                print(
                    f"  {method:7s} AUROC {s['auroc']['median']:.3f} "
                    f"[{s['auroc']['min']:.3f},{s['auroc']['max']:.3f}]  "
                    f"F1 {s['f1']['median']:.3f} "
                    f"[{s['f1']['min']:.3f},{s['f1']['max']:.3f}]")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
