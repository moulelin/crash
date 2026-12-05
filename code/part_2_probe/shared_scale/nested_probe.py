"""Nested grouped probe for one target model on the fixed shared-code pool.

Outer grouped folds are untouched.  Within every outer-train split, an inner
stratified-grouped CV selects the layer; a single fixed-C linear probe is then
fit on all outer-train rows and evaluated once on the outer test fold.  The same
manifest labels/groups and folds are used for every target model.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shared_scale import common as C
else:
    from . import common as C

import train_probes as TP


def _read_info(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _splitter(n_splits: int, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold

    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _fit_predict(
    X_train: np.ndarray,
    y_train: Sequence[str],
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = list(C.LABELS)
    unique = sorted(set(y_train))
    if len(unique) == 1:
        predicted = np.asarray([unique[0]] * len(X_test), dtype=object)
        probabilities = np.zeros((len(X_test), len(labels)), dtype=np.float64)
        probabilities[:, labels.index(unique[0])] = 1.0
        return predicted, probabilities
    probe = TP.make_probe()
    probe.fit(X_train, list(y_train))
    predicted = probe.predict(X_test)
    raw = probe.predict_proba(X_test)
    probabilities = np.zeros((len(X_test), len(labels)), dtype=np.float64)
    class_to_column = {value: index for index, value in enumerate(probe.classes_)}
    for column, label in enumerate(labels):
        if label in class_to_column:
            probabilities[:, column] = raw[:, class_to_column[label]]
    return predicted, probabilities


def _oof_for_layer(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    predicted = np.empty(len(y), dtype=object)
    splitter = _splitter(n_splits, seed)
    for train, test in splitter.split(X, y, groups):
        fold_pred, _ = _fit_predict(X[train], y[train].tolist(), X[test])
        predicted[test] = fold_pred
    return predicted


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(
        y_true, y_pred, labels=list(C.LABELS), average="macro", zero_division=0
    ))


def _select_layer(
    features: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inner_folds: int,
    seed: int,
) -> Tuple[int, List[float]]:
    scores = []
    for layer_index in range(features.shape[1]):
        predicted = _oof_for_layer(
            features[:, layer_index, :], y, groups, inner_folds, seed
        )
        scores.append(_macro_f1(y, predicted))
    # np.argmax resolves exact ties toward the shallower stored layer.
    return int(np.argmax(scores)), scores


def _metrics(
    truth: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
) -> Dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        roc_auc_score,
        roc_curve,
    )

    labels = list(C.LABELS)
    per_class = f1_score(
        truth, predicted, labels=labels, average=None, zero_division=0
    )
    output: Dict[str, Any] = {
        "macro_f1": _macro_f1(truth, predicted),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "per_class_f1": {label: float(value) for label, value in zip(labels, per_class)},
        "class_support": {label: int(np.sum(truth == label)) for label in labels},
    }
    try:
        output["macro_ovr_roc_auc"] = float(roc_auc_score(
            truth, probabilities, labels=labels, multi_class="ovr", average="macro"
        ))
    except ValueError:
        output["macro_ovr_roc_auc"] = None
    re_column = labels.index("runtime_error")
    binary = (truth == "runtime_error").astype(np.int64)
    re_probability = probabilities[:, re_column]
    fpr, tpr, _ = roc_curve(binary, re_probability)

    def tpr_at(limit: float) -> float:
        values = tpr[fpr <= limit + 1e-12]
        return float(values.max()) if len(values) else 0.0

    output["runtime_error_vs_rest"] = {
        "prevalence": float(binary.mean()),
        "roc_auc": float(roc_auc_score(binary, re_probability)),
        "average_precision": float(average_precision_score(binary, re_probability)),
        "tpr_at_fpr_0.05": tpr_at(0.05),
        "tpr_at_fpr_0.10": tpr_at(0.10),
    }
    return output


def _group_bootstrap_gap(
    truth: np.ndarray,
    probe_pred: np.ndarray,
    verbal_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = sorted(set(groups.tolist()))
    group_rows = {group: np.flatnonzero(groups == group) for group in unique_groups}
    gaps = np.empty(n_boot, dtype=np.float64)
    for replicate in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([group_rows[group] for group in sampled])
        gaps[replicate] = (
            _macro_f1(truth[indices], probe_pred[indices])
            - _macro_f1(truth[indices], verbal_pred[indices])
        )
    return {
        "estimate": _macro_f1(truth, probe_pred) - _macro_f1(truth, verbal_pred),
        "ci95": [float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))],
        "n_group_bootstrap": n_boot,
        "seed": seed,
    }


def run(args: argparse.Namespace) -> Tuple[Path, Path]:
    spec = C.model_spec(args.model_index, args.model_tag)
    manifest_rows, manifest_info = C.load_manifest(args.manifest, require_corrected=True)

    hidden_root = Path(args.hidden_dir)
    feature_path = hidden_root / f"{spec['tag']}.last.f16.npy"
    meta_path = hidden_root / f"{spec['tag']}.meta.jsonl"
    hidden_info_path = hidden_root / f"{spec['tag']}.info.json"
    features = np.load(feature_path).astype(np.float32)
    feature_meta = C.read_jsonl(meta_path)
    hidden_info = _read_info(hidden_info_path)

    verbal_root = Path(args.verbal_dir)
    verbal_path = verbal_root / f"{spec['tag']}.verbal.jsonl"
    verbal_info_path = verbal_root / f"{spec['tag']}.verbal.info.json"
    verbal_rows = C.read_jsonl(verbal_path)
    verbal_info = _read_info(verbal_info_path)

    expected_manifest_hash = manifest_info["manifest_file_sha256"]
    for name, info in (("hidden", hidden_info), ("verbal", verbal_info)):
        if info.get("model_id") != spec["model_id"]:
            raise ValueError(f"{name} output belongs to a different target model")
        if info.get("manifest_file_sha256") != expected_manifest_hash:
            raise ValueError(f"{name} output belongs to a different pool manifest")
    if hidden_info.get("prompt_cache_file_sha256") != verbal_info.get("prompt_cache_file_sha256"):
        raise ValueError("hidden and verbal stages did not consume the same prompt cache")
    if features.ndim != 3 or features.shape[0] != len(manifest_rows):
        raise ValueError("hidden feature shape does not match the manifest")
    if len(feature_meta) != len(manifest_rows) or len(verbal_rows) != len(manifest_rows):
        raise ValueError("hidden/verbal outputs are incomplete")
    for position, (item, feature_row, verbal_row) in enumerate(
        zip(manifest_rows, feature_meta, verbal_rows)
    ):
        expected_id = item["pool_item_id"]
        if feature_row.get("pool_item_id") != expected_id or verbal_row.get("pool_item_id") != expected_id:
            raise ValueError(f"item alignment mismatch at row {position}")
        if feature_row.get("input_ids_sha256") != verbal_row.get("input_ids_sha256"):
            raise ValueError(f"hidden/verbal token hash mismatch at row {position}")
        if verbal_row.get("predicted_label") not in C.LABELS:
            raise ValueError(f"unparsed verbal label at row {position}")

    truth = np.asarray([row["true_label"] for row in manifest_rows], dtype=object)
    verbal_pred = np.asarray([row["predicted_label"] for row in verbal_rows], dtype=object)
    # Prefix prevents an accidental cross-benchmark group collision.
    groups = np.asarray([
        f"{row['benchmark']}::{row['group']}" for row in manifest_rows
    ], dtype=object)
    if len(set(groups.tolist())) < args.outer_folds:
        raise ValueError("not enough source groups for outer grouped CV")

    TP._BACKEND["name"] = args.backend
    TP._BACKEND["device"] = args.torch_device
    outer = _splitter(args.outer_folds, args.seed)
    predicted = np.empty(len(truth), dtype=object)
    probabilities = np.zeros((len(truth), len(C.LABELS)), dtype=np.float64)
    outer_fold = np.full(len(truth), -1, dtype=np.int64)
    selected_layer = np.full(len(truth), -1, dtype=np.int64)
    fold_details = []
    layer_numbers = hidden_info["layers"]
    for fold_no, (train, test) in enumerate(outer.split(features[:, 0, :], truth, groups)):
        train_groups = groups[train]
        if len(set(train_groups.tolist())) < args.inner_folds:
            raise ValueError(f"outer fold {fold_no} has too few groups for inner CV")
        layer_index, inner_scores = _select_layer(
            features[train], truth[train], train_groups,
            args.inner_folds, args.seed + 1000 + fold_no,
        )
        fold_pred, fold_probability = _fit_predict(
            features[train, layer_index, :], truth[train].tolist(),
            features[test, layer_index, :],
        )
        predicted[test] = fold_pred
        probabilities[test] = fold_probability
        outer_fold[test] = fold_no
        selected_layer[test] = int(layer_numbers[layer_index])
        fold_details.append({
            "outer_fold": fold_no,
            "n_train": len(train),
            "n_test": len(test),
            "selected_layer_index": layer_index,
            "selected_layer": int(layer_numbers[layer_index]),
            "inner_macro_f1": float(inner_scores[layer_index]),
            "inner_layer_scores": [float(value) for value in inner_scores],
        })
        print(
            f"outer={fold_no} layer={layer_numbers[layer_index]} "
            f"inner_f1={inner_scores[layer_index]:.3f}", flush=True,
        )

    if np.any(outer_fold < 0):
        raise RuntimeError("some rows were never assigned to an outer fold")
    probe_metrics = _metrics(truth, predicted, probabilities)
    verbal_probabilities = np.zeros_like(probabilities)
    for row, label in enumerate(verbal_pred):
        verbal_probabilities[row, list(C.LABELS).index(label)] = 1.0
    verbal_metrics = _metrics(truth, verbal_pred, verbal_probabilities)
    paired_gap = _group_bootstrap_gap(
        truth, predicted, verbal_pred, groups, args.bootstrap, args.seed + 2000
    )

    out_root = Path(args.out_dir)
    result_path = out_root / f"{spec['tag']}.nested.json"
    oof_path = out_root / f"{spec['tag']}.nested_oof.jsonl"
    if (result_path.exists() or oof_path.exists()) and not args.force:
        raise FileExistsError(f"probe output exists; inspect it or pass --force: {result_path}")
    oof_rows = []
    for index, item in enumerate(manifest_rows):
        oof_rows.append({
            "pool_item_id": item["pool_item_id"],
            "problem_id": item["problem_id"],
            "benchmark": item["benchmark"],
            "group": item["group"],
            "true_label": truth[index],
            "verbal_predicted_label": verbal_pred[index],
            "probe_predicted_label": predicted[index],
            "outer_fold": int(outer_fold[index]),
            "selected_layer": int(selected_layer[index]),
            "probabilities": {
                label: float(probabilities[index, column])
                for column, label in enumerate(C.LABELS)
            },
            "input_ids_sha256": feature_meta[index]["input_ids_sha256"],
        })
    C.atomic_write_jsonl(oof_path, oof_rows)
    result = {
        "schema_version": 1,
        "experiment": "fixed-shared-code-scale",
        "model_index": spec["index"],
        "model_tag": spec["tag"],
        "model_id": spec["model_id"],
        "params_b": spec["params_b"],
        "manifest_file_sha256": expected_manifest_hash,
        "prompt_cache_file_sha256": hidden_info["prompt_cache_file_sha256"],
        "n_items": len(truth),
        "n_groups": len(set(groups.tolist())),
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "splitter": "StratifiedGroupKFold(shuffle=True)",
        "seed": args.seed,
        "probe": {
            "type": "StandardScaler + L2 LogisticRegression",
            "C": 1.0,
            "class_weight": "balanced",
            "layer_selection": "inner grouped OOF macro-F1 only",
            "metrics": probe_metrics,
        },
        "verbal": {"metrics": verbal_metrics},
        "paired_probe_minus_verbal_macro_f1": paired_gap,
        "folds": fold_details,
        "feature_file": str(feature_path.resolve()),
        "verbal_file": str(verbal_path.resolve()),
        "oof_file": str(oof_path.resolve()),
    }
    C.atomic_write_json(result_path, result)
    return result_path, oof_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-index", type=int)
    model.add_argument("--model-tag")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--hidden-dir", default=str(C.DEFAULT_RESULTS_DIR / "hidden"))
    parser.add_argument("--verbal-dir", default=str(C.DEFAULT_RESULTS_DIR / "verbal"))
    parser.add_argument("--out-dir", default=str(C.DEFAULT_RESULTS_DIR / "nested"))
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--backend", choices=["sklearn", "torch"], default="torch")
    parser.add_argument("--torch-device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    result, oof = run(parse_args())
    print(f"result: {result}\noof:    {oof}")

