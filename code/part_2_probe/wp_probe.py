"""
Within-problem probe, the confound fix aimed at best-of-n.

The standard T2 probe (train_probes.py) separates pass from fail over the full set, so most of the direction it
learns is problem difficulty (on an easy problem every candidate is likelier to pass). But best-of-n selects among
the k candidates of one problem, where difficulty is constant, so only the candidate's own residual component helps,
and the standard probe drowns it (weak within-problem AUC, sometimes below logprob).

The fix is per-problem demeaning (a fixed-effects or within transform):
  x_i' = x_i - mean_{j in same problem_id}(x_j)
This removes the between-problem (difficulty) component and forces the probe to learn from within-problem variation only.
At deployment the same demeaning uses the mean of that problem's own k candidates, so training and deployment share
one convention, and every candidate of a problem lands in the same GroupKFold test fold, so there is no leakage.

It emits the same OOF p_pass as train_probes T2 and feeds bon_select.py directly:
  results/probes/{tag}.last.wp.oof.jsonl

Usage:
  python wp_probe.py --tag Qwen_Qwen3-8B__Qwen_Qwen3-8B__bigcodebench \
      --layers 8 16 24 32 35 36     # omit to sweep every layer
  python wp_probe.py --tag ... --no-demean   # control: demeaning off reproduces the standard probe
"""
import os
import sys
import json
import warnings
import argparse
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")  # silence the lbfgs ConvergenceWarning spam

DEFAULT_FEAT = os.path.expandvars("${SCRATCH_ROOT}/hidden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "probes")
CRASH = {"compile_error", "runtime_error", "timeout"}


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def per_problem_demean(X, pids):
    """Demean by problem_id. X is [N,d] and pids is [N]."""
    out = X.copy()
    idx = defaultdict(list)
    for i, p in enumerate(pids):
        idx[p].append(i)
    for js in idx.values():
        out[js] -= X[js].mean(0, keepdims=True)
    return out


def oof_pass_proba(X, y, groups, n_folds=5, max_iter=2000, pca=0):
    """GroupKFold OOF, returning p(pass) [N]. y is in {pass,fail}.
    pca>0 first fits PCA to that many dimensions on each fold's training set (pure CPU speedup plus light regularisation); 0 keeps all dimensions.
    On a GPU node prefer pca=0 with the torch backend; on pure CPU with a large model (d=4096) prefer pca=256."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        if pca:
            from sklearn.decomposition import PCA
            pc = PCA(n_components=min(pca, Xtr.shape[1]),
                     svd_solver="randomized", random_state=0).fit(Xtr)
            Xtr, Xte = pc.transform(Xtr), pc.transform(Xte)
        clf = LogisticRegression(class_weight="balanced", max_iter=max_iter, C=1.0)
        clf.fit(Xtr, [y[i] for i in tr])
        pi = list(clf.classes_).index("pass")
        p[te] = clf.predict_proba(Xte)[:, pi]
    return p


def binary_auc(yb, score):
    from sklearn.metrics import roc_auc_score
    if len(set(yb)) < 2:
        return None
    return float(roc_auc_score(yb, score))


def within_problem_auc(pids, ybin, score):
    """Mean AUC of score separating pass from fail within one problem (difficulty held constant), plus the problem count."""
    by = defaultdict(list)
    for i, p in enumerate(pids):
        by[p].append(i)
    aucs = []
    for js in by.values():
        ys = [ybin[j] for j in js]
        if len(set(ys)) < 2:
            continue
        a = binary_auc(ys, [score[j] for j in js])
        if a is not None:
            aucs.append(a)
    return (float(np.mean(aucs)) if aucs else None, len(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features-dir", default=DEFAULT_FEAT)
    ap.add_argument("--pool", default="last")
    ap.add_argument("--layers", type=int, nargs="*", default=None,
                    help="layer indices to sweep; omit for every layer")
    ap.add_argument("--no-demean", action="store_true", help="control: turn per-problem demeaning off")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--pca", type=int, default=0,
                    help="speedup for large models on pure CPU: PCA to this many dimensions per fold (e.g. 256); 0 keeps all")
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()

    meta = load_jsonl(os.path.join(a.features_dir, f"{a.tag}.meta.jsonl"))
    Xmm = np.load(os.path.join(a.features_dir, f"{a.tag}.{a.pool}.f16.npy"),
                  mmap_mode="r")
    assert len(meta) == Xmm.shape[0], (len(meta), Xmm.shape)
    n_layers = Xmm.shape[1]

    keep = [i for i, m in enumerate(meta) if not m.get("truncated")]
    meta = [meta[i] for i in keep]
    pids = [m["problem_id"] for m in meta]
    groups = [m["group"] for m in meta]
    ybin = [1 if m["true_label"] == "passed" else 0 for m in meta]
    y = ["pass" if t else "fail" for t in ybin]
    lp = [m.get("avg_logprob") if m.get("avg_logprob") is not None else 0.0 for m in meta]

    layers = a.layers if a.layers is not None else list(range(n_layers))
    print(f"{a.tag}: N={len(meta)} (dropped {Xmm.shape[0]-len(meta)} truncated), "
          f"demean={'OFF' if a.no_demean else 'ON'}, sweeping layers {layers}")
    lp_wp, lp_np = within_problem_auc(pids, ybin, lp)
    print(f"  [ref] avg_logprob  within-prob AUC={lp_wp:.3f} (n={lp_np}), "
          f"global AUC={binary_auc(ybin, lp):.3f}")

    best = None  # (wp_auc, layer, p_pass)
    for li in layers:
        X = np.ascontiguousarray(Xmm[keep][:, li, :], dtype=np.float32)
        if not a.no_demean:
            X = per_problem_demean(X, pids)
        p = oof_pass_proba(X, y, groups, a.folds, a.max_iter, a.pca)
        wp, npr = within_problem_auc(pids, ybin, p)
        g = binary_auc(ybin, p)
        tag = "*" if (best is None or (wp or 0) > (best[0] or -1)) else " "
        print(f"  layer[{li:2}] within-prob AUC={wp:.3f} (n={npr}) | global AUC={g:.3f} {tag}")
        if best is None or (wp or 0) > (best[0] or -1):
            best = (wp, li, p)

    wp, li, p = best
    suffix = "wp" if not a.no_demean else "wpctrl"
    out = os.path.join(a.out_dir, f"{a.tag}.{a.pool}.{suffix}.oof.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for m, pv in zip(meta, p):
            f.write(json.dumps({"sample_id": m["sample_id"], "p_pass": float(pv),
                                "best_layer": li}) + "\n")
    print(f"  best layer {li}: within-prob AUC={wp:.3f}  -> OOF {out}")


if __name__ == "__main__":
    main()
