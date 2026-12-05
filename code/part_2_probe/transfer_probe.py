"""
Cross-dataset probe transfer, plus linear vs MLP.

Experiment 8 (transfer): is the probe a dataset artifact?
  Select the layer and train a t1 (5-class) LR probe on dataset A, then move it unchanged to dataset B and test.
  This is the real deployment setting, where the probe is trained on the old distribution and used on the new one.
  Reported: macro-F1 and RE-F1 on B, against B's own within-dataset probe.

Experiment 10 (arch): is linearly decodable an underestimate? Would a 2-layer MLP read out more?
  LR against MLP(256) on t1, at the same layer and the same folds (GroupKFold 5).
  MLP about equal to LR means the signal really is linearly readable and the paper's wording is safe;
  MLP far above LR means linearly decodable must be tightened to decodable.

Runs on pure CPU (sklearn); with N about 2000 and d about 4096 it takes minutes to hours.
Output: results/transfer/{model_tag}.transfer.json

Usage:
  python3 transfer_probe.py --model Qwen/Qwen3-8B --datasets lcb codeforces
  python3 transfer_probe.py --model Qwen/Qwen3-8B --datasets lcb bigcodebench codeforces
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

HIDDEN_DIR = os.path.expandvars("${SCRATCH_ROOT}/hidden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "transfer")
LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def load_set(feat_dir, tag, pool):
    """Return X [N,L,d], y, groups, layers (truncated samples removed)."""
    X = np.load(os.path.join(feat_dir, f"{tag}.{pool}.f16.npy")).astype(np.float32)
    meta = load_jsonl(os.path.join(feat_dir, f"{tag}.meta.jsonl"))
    info = json.load(open(os.path.join(feat_dir, f"{tag}.info.json")))
    keep = [i for i, m in enumerate(meta) if not m.get("truncated")]
    X = X[keep]
    y = np.array([meta[i]["true_label"] for i in keep])
    g = np.array([meta[i]["group"] for i in keep])
    return X, y, g, info["layers"]


def fit_lr(Xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    return sc, clf


def scores(y, pred):
    import sklearn.metrics as SM
    f1s = SM.f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    per = {lab: float(f) for lab, f in zip(LABELS, f1s)}
    present = [i for i, lab in enumerate(LABELS) if (y == lab).any()]
    return {"macro_f1": float(np.mean([f1s[i] for i in present])),
            "re_f1": per["runtime_error"], "per_class_f1": per}


def pick_layer(X, y, g, layers, folds=3):
    """Select the layer by GroupKFold inside the training set (macro F1)."""
    from sklearn.model_selection import GroupKFold
    best, best_f1 = None, -1
    for li in range(X.shape[1]):
        preds = np.empty(len(y), dtype=object)
        for tr, te in GroupKFold(folds).split(X[:, li], y, g):
            sc, clf = fit_lr(X[tr, li], y[tr])
            preds[te] = clf.predict(sc.transform(X[te, li]))
        f1 = scores(y, preds)["macro_f1"]
        if f1 > best_f1:
            best, best_f1 = li, f1
    print(f"  selected layer idx={best} (layer {layers[best]}), internal CV macroF1={best_f1:.3f}")
    return best, best_f1


def mlp_vs_lr(X, y, g, li, seed=0, folds=5):
    """LR against MLP at the same layer and folds."""
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    out = {}
    for arch in ("linear", "mlp"):
        preds = np.empty(len(y), dtype=object)
        for tr, te in GroupKFold(folds).split(X[:, li], y, g):
            sc = StandardScaler().fit(X[tr, li])
            if arch == "linear":
                _, clf = fit_lr(X[tr, li], y[tr])
                preds[te] = clf.predict(sc.transform(X[te, li]))
            else:
                clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                    early_stopping=True, random_state=seed)
                clf.fit(sc.transform(X[tr, li]), y[tr])
                preds[te] = clf.predict(sc.transform(X[te, li]))
        out[arch] = scores(y, preds)
        print(f"  [{arch:6}] macroF1={out[arch]['macro_f1']:.3f} "
              f"RE-F1={out[arch]['re_f1']:.3f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--datasets", nargs="+", default=["lcb", "codeforces"])
    p.add_argument("--pool", default="last")
    p.add_argument("--features-dir", default=HIDDEN_DIR)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    mt = a.model.replace("/", "_")
    sets = {}
    for d in a.datasets:
        tag = f"{mt}__{mt}__{d}"
        try:
            sets[d] = load_set(a.features_dir, tag, a.pool)
            print(f"{d}: N={len(sets[d][1])}, L={sets[d][0].shape[1]}")
        except FileNotFoundError as e:
            print(f"[!] skipping {d}: {e}")

    results = {"model": a.model, "pool": a.pool, "transfer": [], "arch": {}}

    # ---- layer selection (once per dataset) ----
    best_layer = {}
    for d, (X, y, g, layers) in sets.items():
        print(f"\n== {d}: layer selection ==")
        li, f1 = pick_layer(X, y, g, layers)
        best_layer[d] = (li, f1)

    # ---- experiment 8: train on A, test on B (all pairs) ----
    for da, (Xa, ya, ga, la) in sets.items():
        li, in_f1 = best_layer[da]
        sc, clf = fit_lr(Xa[:, li], ya)
        for db, (Xb, yb, gb, lb) in sets.items():
            if da == db:
                continue
            # the target set uses the same physical layer number; when layer counts differ the same index is used (same pool and model, so numbering matches)
            lj = li if li < Xb.shape[1] else Xb.shape[1] - 1
            met = scores(yb, clf.predict(sc.transform(Xb[:, lj])))
            row = {"train": da, "test": db, "layer_idx": li,
                   "within_train_cv_macro_f1": in_f1, **met}
            results["transfer"].append(row)
            print(f"[{da} -> {db}] macroF1={met['macro_f1']:.3f} "
                  f"RE-F1={met['re_f1']:.3f}")

    # ---- experiment 10: LR against MLP per dataset ----
    for d, (X, y, g, layers) in sets.items():
        print(f"\n== {d}: linear vs MLP (layer idx {best_layer[d][0]}) ==")
        results["arch"][d] = mlp_vs_lr(X, y, g, best_layer[d][0], a.seed)

    out = os.path.join(OUT_DIR, f"{mt}.transfer.json")
    json.dump(results, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
