"""Nested layer selection for the emission-position analysis.

tab_position is the evidence for the report-interface story, but its Know AUC
columns come from the adaptive best layer, which is chosen on the same rows it
is scored on.  This redoes the three reported positions under the protocol the
main table already uses: an inner grouped scan on outer-train only, then one
probe refit at that layer and evaluated on the untouched outer fold.

Positions kept are the three the table reports, code_last / prompt_last /
ans_pre_label.  The task is RE-vs-rest, since that is the column at stake, and
the inner criterion is inner-OOF RE AUROC rather than five-way macro-F1 so the
selection objective matches what is reported.
"""

import argparse
import glob
import json
import os

import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_probes as TP  # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
WANT_POS = ["code_last", "prompt_last", "ans_pre_label"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def fit_predict(Xtr, ytr, Xte):
    """Same objective as train_probes.make_probe, on GPU when available.

    A nested scan is 37 layers x 4 inner x 5 outer fits per position, so the
    sklearn path is far too slow to run over twenty cells.
    """
    if len(set(ytr)) < 2:
        return np.full(len(Xte), float(ytr[0]))
    clf = TP.make_probe()
    clf.fit(Xtr, list(ytr))
    return clf.predict_proba(Xte)[:, list(clf.classes_).index(1)]


def inner_select(X, y, groups, inner_folds):
    """Layer maximising inner grouped OOF RE AUROC, using outer-train only."""
    best_li, best = 0, -np.inf
    gkf = GroupKFold(n_splits=inner_folds)
    for li in range(X.shape[1]):
        s = np.zeros(len(y))
        for tr, te in gkf.split(X[:, li, :], y, groups):
            s[te] = fit_predict(X[tr, li, :], y[tr], X[te, li, :])
        if len(set(y)) < 2:
            continue
        auc = roc_auc_score(y, s)
        if auc > best:
            best_li, best = li, auc
    return best_li, float(best)


def nested_auc(X, y, groups, outer, inner):
    score = np.zeros(len(y))
    layers, inner_aucs = [], []
    gkf = GroupKFold(n_splits=outer)
    for tr, te in gkf.split(X[:, 0, :], y, groups):
        li, ia = inner_select(X[tr], y[tr], np.asarray(groups)[tr], inner)
        score[te] = fit_predict(X[tr, li, :], y[tr], X[te, li, :])
        layers.append(li)
        inner_aucs.append(ia)
    return float(roc_auc_score(y, score)), layers, inner_aucs, score


def adaptive_auc(X, y, groups, outer):
    """The published protocol, reproduced so the two can be compared directly."""
    best = -np.inf
    gkf = GroupKFold(n_splits=outer)
    for li in range(X.shape[1]):
        s = np.zeros(len(y))
        for tr, te in gkf.split(X[:, li, :], y, groups):
            s[te] = fit_predict(X[tr, li, :], y[tr], X[te, li, :])
        auc = roc_auc_score(y, s)
        if auc > best:
            best, best_li = auc, li
    return float(best), int(best_li)


def run(tag, a):
    info = json.load(open(f"{POSDIR}/{tag}.positions.info.json"))
    pos_names, layers = info["positions"], info["layers"]
    meta = load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    X = np.load(f"{POSDIR}/{tag}.positions.f16.npy", mmap_mode="r")

    keep = [i for i, m in enumerate(meta)
            if not m.get("truncated") and (m.get("code_len") or 0) > 0]
    M = [meta[i] for i in keep]
    y = np.asarray([m["true_label"] == "runtime_error" for m in M], dtype=int)
    groups = [m["group"] for m in M]
    if y.min() == y.max():
        print(f"skip {tag}: no crash variation")
        return None

    out = {"tag": tag, "n": int(len(y)), "prevalence": float(y.mean()),
           "positions": {}}
    for pname in WANT_POS:
        if pname not in pos_names:
            continue
        p = pos_names.index(pname)
        Xp = np.asarray(X[keep, p], dtype=np.float32)
        n_auc, li_folds, inner_aucs, _ = nested_auc(Xp, y, groups, a.folds, a.inner)
        a_auc, a_li = adaptive_auc(Xp, y, groups, a.folds)
        out["positions"][pname] = {
            "nested_auc": n_auc,
            "adaptive_auc": a_auc,
            "optimism": a_auc - n_auc,
            "nested_fold_layers": [layers[i] for i in li_folds],
            "nested_inner_auc": inner_aucs,
            "adaptive_layer": layers[a_li],
        }
        print(f"  {pname:<14} nested={n_auc:.3f} adaptive={a_auc:.3f} "
              f"opt={a_auc - n_auc:+.3f}", flush=True)
        del Xp

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"{tag}.pos_nested.json"), "w"),
              indent=2)
    print(f"DONE {tag} (n={len(y)}, prev={y.mean():.3f})", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="*", default=None)
    p.add_argument("--out-dir", default="results/robustness/positions_nested")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner", type=int, default=4)
    p.add_argument("--backend", choices=["torch", "sklearn"], default="torch")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    TP._BACKEND["name"] = a.backend
    TP._BACKEND["device"] = a.device
    tags = a.tags or sorted(
        os.path.basename(x)[: -len(".positions.info.json")]
        for x in glob.glob(f"{POSDIR}/*.positions.info.json"))
    for t in tags:
        print(f"=== {t} ===", flush=True)
        try:
            run(t, a)
        except Exception as e:
            print(f"FAIL {t}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
