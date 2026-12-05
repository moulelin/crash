"""Summarize corrected matched-reader cross-author controls for the paper."""

import json
from pathlib import Path

from sklearn.metrics import f1_score

import train_probes as TP

ROOT = Path(__file__).resolve().parent
READER = "Qwen_Qwen3-8B"
AUTHOR = "meta-llama_Llama-3.1-8B-Instruct"
out = {"reader": READER, "author": AUTHOR, "cells": {}}

for data in ("lcb", "codeforces"):
    tag = f"{READER}__{AUTHOR}__{data}"
    records = TP.load_jsonl(str(ROOT / "results/relabel_stdio/cross_records" / f"{tag}.records.jsonl"))
    oof = TP.load_jsonl(str(ROOT / "results/relabel_stdio/cross_fixed" / f"{tag}.last.nested_oof.jsonl"))
    nested = json.load(open(ROOT / "results/relabel_stdio/cross_fixed" / f"{tag}.last.nested.json"))
    by_id = {r["sample_id"]: r for r in records}
    rows = [by_id[r["sample_id"]] for r in oof]
    y = [r["true_label"] for r in rows]
    verbal = [r.get("predicted_label") or "unknown" for r in rows]
    self_verbal = [r.get("self_predicted_label") or "unknown" for r in rows]
    classes = sorted(set(y))
    idx = list(range(len(rows))); groups = [r["group"] for r in rows]
    spred, sproba, sclasses = TP.oof_surface(rows, idx, y, groups, 5)
    re_rows = [i for i, v in enumerate(y) if v == "runtime_error"]
    cell = {
        "n": len(y),
        "probe_macro_f1": nested["nested"]["macro_f1"],
        "probe_re_auc": nested["nested"]["runtime_error_vs_rest"]["roc_auc"],
        "verbal_macro_f1": float(f1_score(y, verbal, labels=classes, average="macro", zero_division=0)),
        "self_verbal_macro_f1": float(f1_score(y, self_verbal, labels=classes, average="macro", zero_division=0)),
        "verbal_re_f1": float(f1_score(y, verbal, labels=["runtime_error"], average="macro", zero_division=0)),
        "verbal_re_accuracy": sum(verbal[i] == "runtime_error" for i in re_rows) / len(re_rows),
        "re_to_wa": sum(verbal[i] == "wrong_answer" for i in re_rows),
        "n_re": len(re_rows),
        "surface_macro_f1": TP.clf_metrics(y, list(spred), sclasses, sproba)["macro_f1"],
        "selection_protocol": nested["selection_protocol"],
    }
    out["cells"][data] = cell
    print(data, cell)

path = ROOT / "results/relabel_stdio/cross_fixed/summary.json"
json.dump(out, open(path, "w"), indent=2)
print("wrote", path)
