"""
Nested (fold-external) layer selection for the probe: a robustness control
against best-layer adaptivity.

Protocol (t1, 5-class):
  outer GroupKFold(5) over the same groups as train_probes.py.
  For each outer fold: inner GroupKFold(4) on the outer-train subset only;
  the layer maximizing inner-OOF macro-F1 is selected; ONE probe
  (StandardScaler + LogisticRegression, C=1.0 fixed a priori, class_weight
  balanced -- identical to train_probes.py, C is never tuned) is trained on
  the full outer-train at that layer and evaluated on the untouched outer fold.
  Pooled outer predictions give the nested macro-F1 / per-class F1.

Output: results/nested/{tag}.{pool}.nested.json with nested vs adaptive metrics,
plus {tag}.{pool}.nested_oof.jsonl with the untouched outer-fold predictions.

Usage (GPU container):
  python3 nested_probes.py --cells Qwen_Qwen3-8B:lcb Qwen_Qwen3-8B:codeforces
  python3 nested_probes.py --all-main   # 10 models x 3 benchmarks
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_probes as TP  # noqa: E402  (reuse loaders, probe, oof, metrics)

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "nested")

MAIN_MODELS = [
    "Qwen_Qwen3-0.6B", "Qwen_Qwen3-1.7B", "Qwen_Qwen3-4B", "Qwen_Qwen3-8B",
    "Qwen_Qwen3-14B", "Qwen_Qwen3-32B",
    "meta-llama_Llama-3.2-1B-Instruct", "meta-llama_Llama-3.2-3B-Instruct",
    "meta-llama_Llama-3.1-8B-Instruct", "meta-llama_Llama-3.3-70B-Instruct",
]
MAIN_DATA = ["lcb", "codeforces", "bigcodebench"]


def inner_layer_select(X3d, y, groups, inner_folds):
    """Scan all layers with inner grouped OOF, return argmax layer by macro-F1."""
    from sklearn.metrics import f1_score
    classes = sorted(set(y))
    best_li, best_f1 = 0, -1.0
    for li in range(X3d.shape[1]):
        pred, _, _, _ = TP.oof_predict(X3d[:, li, :], y, groups, inner_folds)
        f1 = f1_score(y, list(pred), labels=classes, average="macro",
                      zero_division=0)
        if f1 > best_f1:
            best_li, best_f1 = li, f1
    return best_li, best_f1


def run_cell(model, data, a):
    tag = f"{model}__{model}__{data}"
    out_path = os.path.join(a.out_dir, f"{tag}.{a.pool}.nested.json")
    if os.path.exists(out_path) and not a.force:
        print(f"[skip] {out_path} exists")
        return
    rec_path = os.path.join(a.record_dir, f"{model}__{data}.records.jsonl")
    # TP.load_features validates direct metadata and safely recovers metadata
    # from the same encoder's BCB extraction for older cells.  This keeps the
    # nested run independent of an adaptive probe.json prerequisite.
    X3d, meta, info = TP.load_features(a.features_dir, tag, a.pool)
    recs_full = {r["sample_id"]: r for r in TP.load_jsonl(rec_path)}
    rows = []
    for i, m in enumerate(meta):
        r = dict(recs_full[m["sample_id"]])
        r["_row"] = i
        rows.append(r)
    keep = [r for r in rows if not r.get("truncated") and r["code"].strip()]
    X3d = X3d[[r["_row"] for r in keep]]
    recs = keep
    y, v, idx = TP.task_y("t1", recs)
    groups = [recs[i]["group"] for i in idx]
    Xt = X3d[idx]
    print(f"{tag}: n={len(y)} layers={Xt.shape[1]} d={Xt.shape[2]}", flush=True)

    from sklearn.model_selection import GroupKFold
    classes = sorted(set(y))
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(classes)), dtype=np.float64)
    outer_fold = np.full(len(y), -1, dtype=int)
    selected_layer = np.full(len(y), -1, dtype=int)
    fold_layers, fold_inner_f1 = [], []
    gkf = GroupKFold(n_splits=a.folds)
    ga = np.array(groups)
    for fno, (tr, te) in enumerate(gkf.split(Xt[:, 0, :], y, groups)):
        ytr = [y[i] for i in tr]
        gtr = list(ga[tr])
        li, inner_f1 = inner_layer_select(Xt[tr], ytr, gtr, a.inner_folds)
        clf = TP.make_probe()
        clf.fit(Xt[tr, li, :], ytr)
        pred[te] = clf.predict(Xt[te, li, :])
        pp = clf.predict_proba(Xt[te, li, :])
        cmap = {c: j for j, c in enumerate(clf.classes_)}
        for j, c in enumerate(classes):
            if c in cmap:
                proba[te, j] = pp[:, cmap[c]]
        outer_fold[te] = fno
        selected_layer[te] = int(info["layers"][li])
        fold_layers.append(int(info["layers"][li]))
        fold_inner_f1.append(float(inner_f1))
        print(f"  outer fold {fno}: layer={info['layers'][li]} "
              f"(inner F1 {inner_f1:.3f})", flush=True)

    nested = TP.clf_metrics(y, list(pred), classes, proba)

    # RE-vs-rest threshold-free metrics are essential when crash prevalence is
    # high (notably on BigCodeBench), where per-class F1 can be beaten by an
    # always-RE classifier.  These scores use only untouched outer-fold rows.
    from sklearn.metrics import (average_precision_score, f1_score,
                                 roc_auc_score, roc_curve)
    re_col = classes.index("runtime_error") if "runtime_error" in classes else None
    re_eval = None
    if re_col is not None:
        y_re = np.asarray([v == "runtime_error" for v in y], dtype=int)
        p_re = proba[:, re_col]
        prevalence = float(y_re.mean())
        fpr, tpr, _ = roc_curve(y_re, p_re)

        def tpr_at(limit):
            eligible = tpr[fpr <= limit + 1e-12]
            return float(eligible.max()) if len(eligible) else 0.0

        re_eval = {
            "prevalence": prevalence,
            "roc_auc": float(roc_auc_score(y_re, p_re)),
            "average_precision": float(average_precision_score(y_re, p_re)),
            "tpr_at_fpr_0.05": tpr_at(0.05),
            "tpr_at_fpr_0.10": tpr_at(0.10),
            "always_re_f1": float(f1_score(y_re, np.ones_like(y_re))),
            "n_positive": int(y_re.sum()),
            "n_total": int(len(y_re)),
        }
        nested["runtime_error_vs_rest"] = re_eval
    nested["class_support"] = {c: int(sum(v == c for v in y)) for c in classes}

    # adaptive reference from the existing probe.json (same folds, best layer
    # chosen on ALL folds -- the number reported in Table 1)
    adaptive = None
    pj = os.path.join(a.probe_dir, f"{tag}.{a.pool}.probe.json")
    if os.path.exists(pj):
        t1 = json.load(open(pj))["tasks"]["t1"]
        adaptive = {"macro_f1": t1["probe"]["macro_f1"],
                    "per_class_f1": t1["probe"]["per_class_f1"],
                    "best_layer": t1["best_layer"]}

    res = {"tag": tag, "pool": a.pool, "n": len(y),
           "outer_folds": a.folds, "inner_folds": a.inner_folds,
           "fold_layers": fold_layers, "fold_inner_f1": fold_inner_f1,
           "nested": nested, "adaptive": adaptive}
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    oof_path = os.path.join(a.out_dir, f"{tag}.{a.pool}.nested_oof.jsonl")
    with open(oof_path, "w", encoding="utf-8") as out:
        for j, rec_i in enumerate(idx):
            r = recs[rec_i]
            row = {
                "sample_id": r["sample_id"],
                "problem_id": r.get("problem_id"),
                "group": r.get("group"),
                "true_label": y[j],
                "predicted_label": str(pred[j]),
                "outer_fold": int(outer_fold[j]),
                "selected_layer": int(selected_layer[j]),
                "probabilities": {c: float(proba[j, k])
                                  for k, c in enumerate(classes)},
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    d_mac = (nested["macro_f1"] - adaptive["macro_f1"]) if adaptive else None
    print(f"  nested macroF1={nested['macro_f1']:.3f} "
          f"RE={nested['per_class_f1'].get('runtime_error', float('nan')):.3f}"
          + (f" AUC={re_eval['roc_auc']:.3f} AP={re_eval['average_precision']:.3f}"
             if re_eval else "")
          + (f"  (adaptive {adaptive['macro_f1']:.3f}, delta {d_mac:+.3f})"
             if adaptive else "") + f" -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", nargs="*", default=None,
                   help="model:data pairs, e.g. Qwen_Qwen3-8B:lcb")
    p.add_argument("--all-main", action="store_true")
    p.add_argument("--features-dir", default=TP.DEFAULT_FEAT)
    p.add_argument("--record-dir", default=os.path.join(
        os.path.dirname(__file__), "results", "records"))
    p.add_argument("--probe-dir", default=os.path.join(
        os.path.dirname(__file__), "results", "probes"))
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--pool", default="last")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=4)
    p.add_argument("--backend", default="torch", choices=["sklearn", "torch"])
    p.add_argument("--torch-device", default="cuda")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    TP._BACKEND["name"] = a.backend
    TP._BACKEND["device"] = a.torch_device

    if a.all_main:
        cells = [(m, d) for m in MAIN_MODELS for d in MAIN_DATA]
    else:
        cells = [tuple(c.split(":")) for c in (a.cells or [])]
    if not cells:
        p.error("give --cells or --all-main")
    for m, d in cells:
        try:
            run_cell(m, d, a)
        except Exception as e:
            print(f"[fail] {m}:{d}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
