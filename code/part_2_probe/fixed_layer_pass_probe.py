"""Leakage-resistant pass/fail OOF scores for best-of-n selection.

For each outer problem/contest fold, reuse the layer selected by the fully
nested five-way (t1) analysis using only that fold's training side.  Fit a
fresh pass/fail (t2) linear readout on the outer-training rows and score the
untouched outer-test rows.  Thus neither t2 test labels nor test features
choose the layer.  No hidden-state extraction or layer scan is required.
"""

import argparse
import json
import os

import numpy as np
from sklearn.model_selection import GroupKFold

import train_probes as TP


HERE = os.path.dirname(__file__)
MODELS = [
    "Qwen_Qwen3-0.6B", "Qwen_Qwen3-1.7B", "Qwen_Qwen3-4B",
    "Qwen_Qwen3-8B", "Qwen_Qwen3-14B", "Qwen_Qwen3-32B",
    "meta-llama_Llama-3.2-1B-Instruct",
    "meta-llama_Llama-3.2-3B-Instruct",
    "meta-llama_Llama-3.1-8B-Instruct",
    "meta-llama_Llama-3.3-70B-Instruct",
]
BENCHMARKS = ["lcb", "codeforces"]


def run_cell(model, benchmark, args):
    tag = f"{model}__{model}__{benchmark}"
    nested_path = os.path.join(
        args.nested_dir, f"{tag}.{args.pool}.nested.json")
    nested = json.load(open(nested_path, encoding="utf-8"))
    fold_layers = [int(value) for value in nested["fold_layers"]]

    features, metadata, info = TP.load_features(
        args.features_dir, tag, args.pool)
    layer_index = {int(layer): index
                   for index, layer in enumerate(info["layers"])}
    missing = [layer for layer in fold_layers if layer not in layer_index]
    if missing:
        raise ValueError(f"layers absent for {tag}: {missing}")

    record_path = os.path.join(
        args.record_dir, f"{model}__{benchmark}.records.jsonl")
    by_id = {row["sample_id"]: row for row in TP.load_jsonl(record_path)}
    rows = []
    for feature_row, meta in enumerate(metadata):
        row = dict(by_id[meta["sample_id"]])
        row["_feature_row"] = feature_row
        rows.append(row)
    rows = [row for row in rows
            if not row.get("truncated") and row.get("code", "").strip()]
    features = features[[row["_feature_row"] for row in rows]]

    labels, _, subset = TP.task_y("t2", rows)
    groups = [rows[index]["group"] for index in subset]
    matrix = features[subset]
    p_pass = np.full(len(labels), np.nan, dtype=np.float64)
    outer_fold = np.full(len(labels), -1, dtype=np.int64)
    selected_layer = np.full(len(labels), -1, dtype=np.int64)

    splitter = GroupKFold(n_splits=len(fold_layers))
    for fold, (train, test) in enumerate(
            splitter.split(matrix[:, 0, :], labels, groups)):
        layer = fold_layers[fold]
        probe = TP.make_probe()
        probe.fit(matrix[train, layer_index[layer], :],
                  [labels[index] for index in train])
        probability = probe.predict_proba(
            matrix[test, layer_index[layer], :])
        pass_column = list(probe.classes_).index("pass")
        p_pass[test] = probability[:, pass_column]
        outer_fold[test] = fold
        selected_layer[test] = layer

    if np.isnan(p_pass).any() or (outer_fold < 0).any():
        raise RuntimeError(f"incomplete OOF predictions for {tag}")

    os.makedirs(args.out_dir, exist_ok=True)
    output_path = os.path.join(args.out_dir, f"{tag}.last.oof.jsonl")
    with open(output_path, "w", encoding="utf-8") as handle:
        for position, row_index in enumerate(subset):
            row = rows[row_index]
            handle.write(json.dumps({
                "sample_id": row["sample_id"],
                "problem_id": row.get("problem_id"),
                "group": row.get("group"),
                "true_label": row.get("true_label"),
                "p_pass": float(p_pass[position]),
                "outer_fold": int(outer_fold[position]),
                "selected_layer": int(selected_layer[position]),
                "selection_source": nested_path,
            }) + "\n")
    print(f"{tag}: n={len(labels)} -> {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", default=TP.DEFAULT_FEAT)
    parser.add_argument("--record-dir", default=os.path.join(HERE, "results", "records"))
    parser.add_argument("--nested-dir", default=os.path.join(HERE, "results", "nested"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results", "bon", "fixed_t2_oof"))
    parser.add_argument("--pool", default="last")
    parser.add_argument("--backend", choices=["torch", "sklearn"], default="torch")
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS,
                        help="defaults to the two published benchmarks; pass "
                             "bigcodebench to extend the best-of-n analysis")
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    TP._BACKEND["name"] = args.backend
    TP._BACKEND["device"] = "cuda"
    for model in args.models:
        for benchmark in args.benchmarks:
            run_cell(model, benchmark, args)


if __name__ == "__main__":
    main()
