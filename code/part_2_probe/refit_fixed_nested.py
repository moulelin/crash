"""Fast corrected-label sensitivity using pre-correction nested fold layers.

For each outer GroupKFold split, reuse only the layer identifier selected by
the original fully nested run. Refit the classifier on corrected outer-train
labels and evaluate corrected outer-test labels. Thus no corrected test label
selects a layer, while avoiding a deadline-time repeat of the full inner scan.
"""

import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

import train_probes as TP


def run(model, data, a):
    reader = a.feature_reader or model
    author = a.feature_author or model
    tag = f"{reader}__{author}__{data}"
    selection_tag = f"{model}__{model}__{data}"
    original_path = os.path.join(
        a.original_nested_dir, f"{selection_tag}.{a.pool}.nested.json")
    original = json.load(open(original_path, encoding="utf-8"))
    fold_layers = original["fold_layers"]
    n_folds = int(original.get("outer_folds", len(fold_layers)))
    if len(fold_layers) != n_folds:
        raise ValueError(f"bad fold layer count in {original_path}")

    X3d, meta, info = TP.load_features(a.features_dir, tag, a.pool)
    layer_to_index = {int(v): i for i, v in enumerate(info["layers"])}
    missing = [v for v in fold_layers if int(v) not in layer_to_index]
    if missing:
        raise ValueError(f"selected layers absent from tensor for {tag}: {missing}")

    record_tag = tag if (a.feature_reader or a.feature_author) else f"{model}__{data}"
    rec_path = os.path.join(a.record_dir, f"{record_tag}.records.jsonl")
    recs_by_id = {r["sample_id"]: r for r in TP.load_jsonl(rec_path)}
    rows = []
    for i, m in enumerate(meta):
        r = dict(recs_by_id[m["sample_id"]]); r["_row"] = i; rows.append(r)
    recs = [r for r in rows if not r.get("truncated") and r["code"].strip()]
    X3d = X3d[[r["_row"] for r in recs]]
    y, _, idx = TP.task_y("t1", recs)
    Xt = X3d[idx]
    groups = [recs[i]["group"] for i in idx]
    classes = sorted(set(y))

    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(classes)), dtype=np.float64)
    outer_fold = np.full(len(y), -1, dtype=int)
    selected_layer = np.full(len(y), -1, dtype=int)
    gkf = GroupKFold(n_splits=n_folds)
    for fno, (tr, te) in enumerate(gkf.split(Xt[:, 0, :], y, groups)):
        layer = int(fold_layers[fno]); li = layer_to_index[layer]
        clf = TP.make_probe(); clf.fit(Xt[tr, li, :], [y[i] for i in tr])
        pred[te] = clf.predict(Xt[te, li, :])
        pp = clf.predict_proba(Xt[te, li, :])
        cmap = {c: j for j, c in enumerate(clf.classes_)}
        for j, c in enumerate(classes):
            if c in cmap: proba[te, j] = pp[:, cmap[c]]
        outer_fold[te] = fno; selected_layer[te] = layer
        print(f"  fold {fno}: fixed layer={layer}", flush=True)

    nested = TP.clf_metrics(y, list(pred), classes, proba)
    if "runtime_error" in classes:
        col = classes.index("runtime_error")
        yr = np.asarray([v == "runtime_error" for v in y], dtype=int); pr = proba[:, col]
        fpr, tpr, _ = roc_curve(yr, pr)
        at = lambda lim: float(tpr[fpr <= lim + 1e-12].max()) if np.any(fpr <= lim + 1e-12) else 0.0
        nested["runtime_error_vs_rest"] = {
            "prevalence": float(yr.mean()), "roc_auc": float(roc_auc_score(yr, pr)),
            "average_precision": float(average_precision_score(yr, pr)),
            "tpr_at_fpr_0.05": at(0.05), "tpr_at_fpr_0.10": at(0.10),
            "always_re_f1": float(f1_score(yr, np.ones_like(yr))),
            "n_positive": int(yr.sum()), "n_total": int(len(yr)),
        }
    nested["class_support"] = {c: int(sum(v == c for v in y)) for c in classes}

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{tag}.{a.pool}.nested.json")
    json.dump({
        "tag": tag, "pool": a.pool, "n": len(y), "outer_folds": n_folds,
        "inner_folds": original.get("inner_folds"), "fold_layers": fold_layers,
        "selection_protocol": "precorrection_nested_layers_fixed_for_relabel_sensitivity",
        "selection_source": original_path, "nested": nested, "adaptive": None,
    }, open(out, "w", encoding="utf-8"), indent=2)
    oof = os.path.join(a.out_dir, f"{tag}.{a.pool}.nested_oof.jsonl")
    with open(oof, "w", encoding="utf-8") as fh:
        for j, rec_i in enumerate(idx):
            r = recs[rec_i]
            fh.write(json.dumps({
                "sample_id": r["sample_id"], "problem_id": r.get("problem_id"),
                "group": r.get("group"), "true_label": y[j],
                "predicted_label": str(pred[j]), "outer_fold": int(outer_fold[j]),
                "selected_layer": int(selected_layer[j]),
                "probabilities": {c: float(proba[j, k]) for k, c in enumerate(classes)},
            }) + "\n")
    re = nested.get("runtime_error_vs_rest", {})
    print(f"DONE {tag}: macroF1={nested['macro_f1']:.3f} "
          f"RE-AUC={re.get('roc_auc', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cells", nargs="+", required=True)
    p.add_argument("--features-dir", default=TP.DEFAULT_FEAT)
    p.add_argument("--record-dir", default="results/relabel_stdio")
    p.add_argument("--original-nested-dir", default="results/nested")
    p.add_argument("--out-dir", default="results/relabel_stdio/nested")
    p.add_argument("--pool", default="last")
    p.add_argument("--feature-reader", default=None,
                   help="optional cross-author hidden-state reader tag")
    p.add_argument("--feature-author", default=None,
                   help="optional cross-author code-author tag")
    p.add_argument("--backend", choices=["torch", "sklearn"], default="torch")
    a = p.parse_args(); TP._BACKEND["name"] = a.backend; TP._BACKEND["device"] = "cuda"
    for cell in a.cells:
        model, data = cell.split(":", 1); run(model, data, a)
