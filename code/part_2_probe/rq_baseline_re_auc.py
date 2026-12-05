"""Crash-class AUROC for the probe and every control.

The published baseline table (tables/tab_baselines.tex) only compares controls
on five-way macro-F1, while the paper's headline number is RE-vs-rest AUROC.
This script closes that gap: for each cell it reuses the exact outer folds that
produced the reported probe AUROC (read back from the stored OOF rows, so the
split is identical by construction rather than by re-derivation) and scores
every control on the same crash-vs-rest task.

Controls
  surface   fold-local TF-IDF code tokens + length/line count
  lenonly   length and line count only, the crudest possible shortcut
  logprob   mean generation log-probability
  ast       deterministic parse check (1 = does not compile)
  shuffle   hidden-state probe on labels permuted inside each training fold

Outputs one JSON per cell plus a pooled summary with paired group-cluster
bootstrap intervals on AUROC(probe) - AUROC(control): problems on LCB/BCB and
whole contests on Codeforces.
"""

import argparse
import json
import os

import sys

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_probes as TP  # noqa: E402

RE = "runtime_error"


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def cell_paths(model, data, a):
    """LCB/Codeforces use the corrected-label refit; BigCodeBench is direct."""
    if data == "bigcodebench":
        return (os.path.join(a.record_dir, f"{model}__{data}.records.jsonl"),
                os.path.join(a.nested_dir,
                             f"{model}__{model}__{data}.{a.pool}.nested_oof.jsonl"))
    return (os.path.join(a.relabel_dir, f"{model}__{data}.records.jsonl"),
            os.path.join(a.relabel_dir, "nested",
                         f"{model}__{model}__{data}.{a.pool}.nested_oof.jsonl"))


def oof_scores(fit, xtr, ytr, xte):
    """P(RE) from a fold-local classifier, robust to a fold with no crash."""
    if len(set(ytr)) < 2:
        return np.full(xte.shape[0], float(ytr[0] == 1))
    fit.fit(xtr, ytr)
    return fit.predict_proba(xte)[:, list(fit.classes_).index(1)]


def surface_scores(codes, yb, folds, use_tfidf=True):
    num = np.asarray([[len(c) / 1000.0, c.count("\n") / 100.0] for c in codes])
    out = np.zeros(len(codes))
    for f in sorted(set(folds)):
        te = folds == f
        tr = ~te
        if use_tfidf:
            vec = TfidfVectorizer(analyzer="word",
                                  token_pattern=r"[A-Za-z_]+|[^\sA-Za-z_]",
                                  max_features=3000)
            xtr = vec.fit_transform([c for c, m in zip(codes, tr) if m])
            xte = vec.transform([c for c, m in zip(codes, te) if m])
            xtr = sparse.hstack([xtr, sparse.csr_matrix(num[tr])]).tocsr()
            xte = sparse.hstack([xte, sparse.csr_matrix(num[te])]).tocsr()
        else:
            sc = StandardScaler().fit(num[tr])
            xtr, xte = sc.transform(num[tr]), sc.transform(num[te])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        out[te] = oof_scores(clf, xtr, yb[tr], xte)
    return out


def scalar_scores(vals, yb, folds):
    v = np.asarray(vals, dtype=float).reshape(-1, 1)
    out = np.zeros(len(v))
    for f in sorted(set(folds)):
        te = folds == f
        tr = ~te
        sc = StandardScaler().fit(v[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        out[te] = oof_scores(clf, sc.transform(v[tr]), yb[tr], sc.transform(v[te]))
    return out


def ast_scores(codes):
    out = np.zeros(len(codes))
    for i, c in enumerate(codes):
        try:
            compile(c, "<sol>", "exec")
        except Exception:
            out[i] = 1.0
    return out


def probe_scores(X, yb, folds, layers, permute_rng=None):
    """Logistic probe at each fold's own selected layer.

    Uses train_probes.make_probe so the floor control carries exactly the
    capacity and objective of the probe it is being compared against, and so the
    permuted-label control does too.  The torch backend matters here: permuted
    labels are not separable, so the sklearn solver runs to its iteration cap
    and costs a minute or more per cell on the larger benchmarks.
    """
    out = np.zeros(len(yb))
    for f in sorted(set(folds)):
        te = folds == f
        tr = ~te
        li = layers[f]
        ytr = permute_rng.permutation(yb[tr]) if permute_rng is not None else yb[tr]
        if len(set(ytr)) < 2:
            out[te] = float(ytr[0])
            continue
        clf = TP.make_probe()
        clf.fit(X[tr, li, :], list(ytr))
        out[te] = clf.predict_proba(X[te, li, :])[:, list(clf.classes_).index(1)]
    return out


def shuffle_scores(X, yb, folds, layers, rng):
    return probe_scores(X, yb, folds, layers, permute_rng=rng)


def layer_index(a, model, tag):
    """Map a stored layer identifier to its column in the feature tensor."""
    info_p = os.path.join(a.features_dir, f"{tag}.info.json")
    if not os.path.exists(info_p):
        info_p = os.path.join(
            a.features_dir, f"{model}__{model}__bigcodebench.info.json")
    return {int(v): i for i, v in enumerate(json.load(open(info_p))["layers"])}


def re_metrics(yb, score):
    fpr, tpr, _ = roc_curve(yb, score)
    at = lambda lim: float(tpr[fpr <= lim + 1e-12].max()) if np.any(fpr <= lim + 1e-12) else 0.0
    return {"roc_auc": float(roc_auc_score(yb, score)),
            "average_precision": float(average_precision_score(yb, score)),
            "tpr_at_fpr_0.05": at(0.05), "tpr_at_fpr_0.10": at(0.10)}


class WeightedAUC:
    """AUROC of one fixed score under arbitrary per-row multiplicities.

    A cluster bootstrap only changes how many times each row appears, never the
    scores, so the sort can be done once up front.  Walking the pre-sorted tied
    groups then gives the Mann-Whitney statistic in a single vectorised pass,
    which is what makes ten thousand resamples per control affordable on the
    larger benchmarks.
    """

    def __init__(self, y, score):
        order = np.argsort(score, kind="mergesort")
        s = np.asarray(score)[order]
        self.y = np.asarray(y)[order]
        self.order = order
        # Boundaries of equal-score runs, so ties get the usual half credit.
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        self.bounds = np.r_[starts, len(s)]
        self.n_tie = len(starts)

    def __call__(self, mult):
        m = mult[self.order]
        pos, neg = m * self.y, m * (1 - self.y)
        gp = np.add.reduceat(pos, self.bounds[:-1])
        gn = np.add.reduceat(neg, self.bounds[:-1])
        npos, nneg = gp.sum(), gn.sum()
        if npos == 0 or nneg == 0:
            return None
        below = np.r_[0.0, np.cumsum(gn)[:-1]]
        return float((gp * (below + 0.5 * gn)).sum() / (npos * nneg))


def paired_boot(yb, a_score, b_score, groups, n_boot, rng):
    """Cluster bootstrap on AUROC(a) - AUROC(b); split groups stay intact."""
    uniq, gidx = np.unique(groups, return_inverse=True)
    auc_a, auc_b = WeightedAUC(yb, a_score), WeightedAUC(yb, b_score)
    diffs = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), size=len(uniq)),
                             minlength=len(uniq))
        mult = counts[gidx].astype(np.float64)
        va, vb = auc_a(mult), auc_b(mult)
        if va is None or vb is None:
            continue
        diffs.append(va - vb)
    if not diffs:
        return None
    d = np.asarray(diffs)
    return {"mean": float(d.mean()),
            "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)),
            "p_gt_0": float((d > 0).mean())}


def run(model, data, a, rng):
    out_path = os.path.join(a.out_dir, f"{model}__{model}__{data}.re_auc.json")
    if a.skip_existing and os.path.exists(out_path):
        print(f"[skip] {model}/{data}: already computed", flush=True)
        return None
    rec_path, oof_path = cell_paths(model, data, a)
    oof = load_jsonl(oof_path)
    recs = {r["sample_id"]: r for r in load_jsonl(rec_path)}

    sids = [o["sample_id"] for o in oof]
    yb = np.asarray([o["true_label"] == RE for o in oof], dtype=int)
    folds = np.asarray([o["outer_fold"] for o in oof])
    layers_by_fold = {o["outer_fold"]: o["selected_layer"] for o in oof}
    groups = np.asarray([o.get("group") or o.get("problem_id") for o in oof])
    probe = np.asarray([o["probabilities"].get(RE, 0.0) for o in oof])

    if yb.min() == yb.max():
        print(f"skip {model}/{data}: no crash variation")
        return None

    codes = [recs[s]["code"] for s in sids]
    lp = [recs[s].get("avg_logprob") or 0.0 for s in sids]

    want = set(a.controls)
    scores = {"probe": probe}
    if "surface" in want:
        scores["surface"] = surface_scores(codes, yb, folds, True)
    if "lenonly" in want:
        scores["lenonly"] = surface_scores(codes, yb, folds, False)
    if "logprob" in want:
        scores["logprob"] = scalar_scores(lp, yb, folds)
    if "ast" in want:
        scores["ast"] = ast_scores(codes)

    tag = f"{model}__{model}__{data}"

    # Problem-only ("difficulty floor") probe, read at each fold's own layer so
    # the only difference from the main probe is that the code is not in the
    # prompt.  Regenerated by extract_problemonly.py.
    po_npy = os.path.join(a.features_dir, f"{tag}.problemonly.f16.npy")
    if "floor" in want and os.path.exists(po_npy):
        po = np.load(po_npy).astype(np.float32)
        po_meta = load_jsonl(
            os.path.join(a.features_dir, f"{tag}.problemonly.meta.jsonl"))
        po_row = {m["problem_id"]: i for i, m in enumerate(po_meta)}
        l2i_po = layer_index(a, model, tag)
        pids = [recs[s]["problem_id"] for s in sids]
        if all(p in po_row for p in pids):
            Xpo = po[[po_row[p] for p in pids]]
            lay = {f: l2i_po[int(l)] for f, l in layers_by_fold.items()}
            scores["floor"] = probe_scores(Xpo, yb, folds, lay)
        else:
            print(f"  [floor] {tag}: problem ids do not cover the cell", flush=True)
        del po

    feat = os.path.join(a.features_dir, f"{tag}.{a.pool}.f16.npy")
    if "shuffle" in want and os.path.exists(feat):
        X = np.load(feat).astype(np.float32)
        meta = load_jsonl(os.path.join(a.features_dir, f"{tag}.meta.jsonl"))
        row = {m["sample_id"]: i for i, m in enumerate(meta)}
        l2i = layer_index(a, model, tag)
        Xs = X[[row[s] for s in sids]]
        lay = {f: l2i[int(l)] for f, l in layers_by_fold.items()}
        scores["shuffle"] = shuffle_scores(Xs, yb, folds, lay, rng)
        del X, Xs

    out = {"model": model, "data": data, "n": int(len(yb)),
           "n_crash": int(yb.sum()), "prevalence": float(yb.mean()),
           "fold_layers": {str(k): v for k, v in sorted(layers_by_fold.items())},
           "metrics": {k: re_metrics(yb, v) for k, v in scores.items()},
           "paired_vs_probe": {}}
    for k in scores:
        if k == "probe":
            continue
        out["paired_vs_probe"][k] = paired_boot(
            yb, scores["probe"], scores[k], groups, a.n_boot, rng)

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"{tag}.re_auc.json"), "w"),
              indent=2)
    np.savez_compressed(os.path.join(a.out_dir, f"{tag}.re_scores.npz"),
                        y=yb, groups=groups, folds=folds, sids=np.array(sids),
                        **{k: v for k, v in scores.items()})
    line = "  ".join(f"{k}={out['metrics'][k]['roc_auc']:.3f}" for k in scores)
    print(f"DONE {tag} (n={len(yb)}, prev={yb.mean():.3f})  {line}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", nargs="+", required=True, help="model:data")
    p.add_argument("--features-dir", default=os.path.expandvars("${SCRATCH_ROOT}/hidden"))
    p.add_argument("--record-dir", default="results/records")
    p.add_argument("--relabel-dir", default="results/relabel_stdio")
    p.add_argument("--nested-dir", default="results/nested")
    p.add_argument("--out-dir", default="results/robustness/baseline_re_auc")
    p.add_argument("--pool", default="last")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--backend", choices=["torch", "sklearn"], default="torch",
                   help="solver for the hidden-state controls; torch matches "
                        "the backend that produced the stored probe columns")
    p.add_argument("--device", default="cuda")
    p.add_argument("--controls", nargs="+",
                   default=["surface", "lenonly", "logprob", "ast", "floor",
                            "shuffle"])
    a = p.parse_args()
    TP._BACKEND["name"] = a.backend
    TP._BACKEND["device"] = a.device
    rng = np.random.default_rng(a.seed)
    for cell in a.cells:
        model, data = cell.split(":", 1)
        try:
            run(model, data, a, rng)
        except Exception as e:
            print(f"FAIL {cell}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
