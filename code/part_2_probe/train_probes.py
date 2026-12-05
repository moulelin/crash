"""
Stage 3: linear probe, every baseline, and the confound controls. The core numbers of the paper are computed here.

The probe is deliberately as simple as possible: one LogisticRegression per layer (L2, class_weight=balanced).
The default backend is sklearn on CPU; --backend torch uses an LBFGS implementation of the same
objective on GPU, which takes the layer sweep (all layers x 5 folds x 3 tasks) from hours to minutes
with identical numerical conclusions.
Splitting uses GroupKFold grouped by contest or problem, and every metric is aggregated from out-of-fold predictions.

Three tasks:
  T1  5-way execution outcome   <- aligned with the verbal self-diagnosis, gives the overall say-know gap
  T2  pass/fail binary          <- feeds RQ4 best-of-n
  T3  execution-level error (CE/RE/TLE) vs semantic error (WA), on failing samples only <- representation-level test of the CE paradox

Confound controls, one per mundane explanation:
  (1) difficulty: problemonly probe (problem statement only) = floor; within-problem AUC (pass/fail within one problem)
  (2) surface features: the same LR over code_len, line count, and a TF-IDF bag of words
  (3) noise: retrain on shuffled labels, which should fall to chance
  other baselines: generation avg_logprob, ast.parse, verbal-confidence AUC

Usage:
  python train_probes.py --tag Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb \
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]
EXEC_ERRS = {"compile_error", "runtime_error", "timeout"}
DEFAULT_FEAT = os.path.expandvars("${SCRATCH_ROOT}/hidden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "probes")


# ---------------- data loading ----------------
def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


# pool is "last" / "codemean" / "promptmean" -> read the matching npy and sweep layer by layer.
# Adding a "_layermean" suffix (e.g. "last_layermean") reads the base pool, standardises every
# layer separately and averages them into a single layer, returning [N,1,d] so layer_sweep sweeps 1 layer.
# (Averaging without standardising would be dominated by the large-norm deep layers and become meaningless.)
def load_features(feat_dir, tag, pool):
    base = pool
    layermean = pool.endswith("_layermean")
    if layermean:
        base = pool[: -len("_layermean")]
    X = np.load(os.path.join(feat_dir, f"{tag}.{base}.f16.npy")).astype(np.float32)
    meta = load_jsonl(os.path.join(feat_dir, f"{tag}.meta.jsonl"))
    info_path = os.path.join(feat_dir, f"{tag}.info.json")
    if os.path.exists(info_path):
        info = json.load(open(info_path))
    else:
        # Several older LCB/Codeforces extractions wrote the feature tensor and
        # row metadata but omitted info.json.  The extraction layer list is a
        # property of the encoder, so recover it from the same reader/author
        # tag's BigCodeBench extraction.  Fail closed if its dimensions do not
        # match the tensor instead of silently inventing layer identifiers.
        encoder_tag = tag.rsplit("__", 1)[0]
        fallback = os.path.join(
            feat_dir, f"{encoder_tag}__bigcodebench.info.json")
        if not os.path.exists(fallback):
            raise FileNotFoundError(
                f"missing feature metadata: {info_path}; "
                f"same-encoder fallback also missing: {fallback}")
        info = json.load(open(fallback))
        if len(info.get("layers", [])) != X.shape[1]:
            raise ValueError(
                f"metadata/tensor layer mismatch for {tag}: "
                f"{len(info.get('layers', []))} vs {X.shape[1]} ({fallback})")
        if info.get("hidden_size") not in (None, X.shape[2]):
            raise ValueError(
                f"metadata/tensor hidden-size mismatch for {tag}: "
                f"{info.get('hidden_size')} vs {X.shape[2]} ({fallback})")
        info = dict(info, records=f"recovered-for:{tag}",
                    metadata_source=fallback)
        print(f"[metadata fallback] {tag} <- {fallback}", flush=True)
    assert len(meta) == X.shape[0]
    if layermean:
        mu = X.mean(0, keepdims=True)                 # [1,L,d] per-layer per-dimension mean
        sd = X.std(0, keepdims=True) + 1e-6
        Xn = (X - mu) / sd                            # standardise each layer
        X = Xn.mean(1, keepdims=True)                 # average across layers -> [N,1,d]
        info = dict(info, layers=[-1])                # marker for a single layer (the layer mean)
    return X, meta, info


# ---------------- probe and OOF ----------------
_BACKEND = {"name": "sklearn", "device": "cuda"}


class TorchLR:
    """GPU logistic regression whose objective matches sklearn LogisticRegression
    (L2, C, class_weight=balanced) exactly:
        min 0.5*||W||^2 + C * sum_i w_{y_i} * CE_i
    Standardisation is built in (equivalent to StandardScaler). Full-batch LBFGS runs in under a
    second for a few thousand samples x 4096 dims, taking the per-layer x 5-fold x 3-task sweep from
    hours to minutes. The conclusions are unchanged, it is only faster."""

    def __init__(self, C=1.0, device="cuda", max_iter=300):
        self.C, self.device, self.max_iter = C, device, max_iter

    def fit(self, X, y):
        import torch
        self.classes_ = sorted(set(y))
        cmap = {c: i for i, c in enumerate(self.classes_)}
        yt = torch.tensor([cmap[v] for v in y], device=self.device)
        Xt = torch.tensor(np.ascontiguousarray(X, dtype=np.float32),
                          device=self.device)
        self.mu_ = Xt.mean(0)
        self.sd_ = Xt.std(0).clamp_min(1e-6)
        Xt = (Xt - self.mu_) / self.sd_
        n, d = Xt.shape
        k = len(self.classes_)
        cnt = torch.bincount(yt, minlength=k).float()
        sw = (n / (k * cnt))[yt]  # balanced sample weights
        W = torch.zeros(d, k, device=self.device, requires_grad=True)
        b = torch.zeros(k, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=self.max_iter,
                                line_search_fn="strong_wolfe")
        F = torch.nn.functional

        def closure():
            opt.zero_grad()
            loss = 0.5 * (W * W).sum() + self.C * (
                F.cross_entropy(Xt @ W + b, yt, reduction="none") * sw).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W_, self.b_ = W.detach(), b.detach()
        return self

    def _scores(self, X):
        import torch
        Xt = torch.tensor(np.ascontiguousarray(X, dtype=np.float32),
                          device=self.device)
        return (Xt - self.mu_) / self.sd_ @ self.W_ + self.b_

    def predict_proba(self, X):
        import torch
        return torch.softmax(self._scores(X), dim=1).cpu().numpy()

    def predict(self, X):
        p = self.predict_proba(X)
        return np.array([self.classes_[i] for i in p.argmax(1)], dtype=object)


def make_probe():
    if _BACKEND["name"] == "torch":
        return TorchLR(C=1.0, device=_BACKEND["device"])
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)),
    ])


def oof_predict(X, y, groups, n_folds, probe_factory=make_probe):
    """GroupKFold OOF. Returns (pred[N], proba[N,C], classes, fold_macro_f1s)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score
    classes = sorted(set(y))
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(classes)), dtype=np.float64)
    fold_f1 = []
    gkf = GroupKFold(n_splits=n_folds)
    for tr, te in gkf.split(X, y, groups):
        tr_y = [y[i] for i in tr]
        if len(set(tr_y)) < 2:
            # This fold's training set collapsed to one class (a rare class fell entirely on the test side), so predict a constant without fitting.
            only = tr_y[0]
            pred[te] = only
            proba[te, classes.index(only)] = 1.0
            fold_f1.append(f1_score([y[i] for i in te], [only] * len(te),
                                    labels=classes, average="macro", zero_division=0))
            continue
        clf = probe_factory()
        clf.fit(X[tr], tr_y)
        p = clf.predict_proba(X[te])
        cmap = {c: j for j, c in enumerate(clf.classes_)}
        for j, c in enumerate(classes):
            if c in cmap:
                proba[te, j] = p[:, cmap[c]]
        pr = clf.predict(X[te])
        pred[te] = pr
        fold_f1.append(f1_score([y[i] for i in te], pr, labels=classes,
                                average="macro", zero_division=0))
    return pred, proba, classes, fold_f1


def clf_metrics(y, pred, classes, proba=None):
    from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
    out = {
        "macro_f1": float(f1_score(y, pred, labels=classes, average="macro",
                                   zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "per_class_f1": {c: float(f) for c, f in zip(
            classes, f1_score(y, pred, labels=classes, average=None, zero_division=0))},
    }
    if proba is not None:
        try:
            if len(classes) == 2:
                out["auc"] = float(roc_auc_score(
                    [1 if v == classes[1] else 0 for v in y], proba[:, 1]))
            else:
                out["auc"] = float(roc_auc_score(y, proba, multi_class="ovr",
                                                 average="macro", labels=classes))
        except ValueError:
            out["auc"] = None
    return out


def layer_sweep(X3d, y, groups, n_folds):
    """Per-layer OOF. Returns (per_layer_metrics, best_idx, OOF result of the best layer)."""
    per_layer, best = [], None
    for li in range(X3d.shape[1]):
        pred, proba, classes, fold_f1 = oof_predict(X3d[:, li, :], y, groups, n_folds)
        m = clf_metrics(y, pred, classes, proba)
        m["fold_f1_mean"] = float(np.mean(fold_f1))
        m["fold_f1_std"] = float(np.std(fold_f1))
        per_layer.append(m)
        if best is None or m["macro_f1"] > per_layer[best]["macro_f1"]:
            best = li
        print(f"    layer[{li}] macroF1={m['macro_f1']:.3f}", flush=True)
    bpred, bproba, bclasses, _ = oof_predict(X3d[:, best, :], y, groups, n_folds)
    return per_layer, best, (bpred, bproba, bclasses)


# ---------------- task definitions ----------------
def task_y(task, recs):
    """Return (y, verbal_pred, subset indices). Both y and verbal are string labels."""
    if task == "t1":
        idx = list(range(len(recs)))
        y = [r["true_label"] for r in recs]
        v = [r["predicted_label"] for r in recs]
    elif task == "t2":
        idx = list(range(len(recs)))
        y = ["pass" if r["true_label"] == "passed" else "fail" for r in recs]
        v = ["pass" if r["predicted_label"] == "passed" else
             ("fail" if r["predicted_label"] in LABELS else "unparsed") for r in recs]
    elif task == "t3":
        idx = [i for i, r in enumerate(recs) if r["true_label"] != "passed"]
        y = ["exec" if recs[i]["true_label"] in EXEC_ERRS else "sem" for i in idx]
        v = []
        for i in idx:
            p = recs[i]["predicted_label"]
            v.append("exec" if p in EXEC_ERRS else ("sem" if p == "wrong_answer" else "other"))
    else:
        raise ValueError(task)
    return y, v, idx


def verbal_metrics(y, v, classes):
    from sklearn.metrics import f1_score, balanced_accuracy_score
    return {
        "macro_f1": float(f1_score(y, v, labels=classes, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y, v)) if set(v) <= set(classes) else None,
        "per_class_f1": {c: float(f) for c, f in zip(
            classes, f1_score(y, v, labels=classes, average=None, zero_division=0))},
    }


# ---------------- baselines ----------------
def oof_surface(recs, idx, y, groups, n_folds):
    """Fold-local TF-IDF code tokens + length/line-count baseline.

    The vocabulary and IDF are fitted inside each grouped training fold.  A
    global ``fit_transform`` would let held-out code influence the feature
    representation even though the classifier itself is cross-validated.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from scipy import sparse
    codes = [recs[i]["code"] for i in idx]
    numeric = np.asarray([[len(c) / 1000.0, c.count("\n") / 100.0]
                          for c in codes], dtype=np.float64)
    classes = sorted(set(y))
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(classes)), dtype=np.float64)
    for tr, te in GroupKFold(n_splits=n_folds).split(codes, y, groups):
        tr_y = [y[i] for i in tr]
        if len(set(tr_y)) < 2:
            only = tr_y[0]
            pred[te] = only
            proba[te, classes.index(only)] = 1.0
            continue
        vec = TfidfVectorizer(
            analyzer="word", token_pattern=r"[A-Za-z_]+|[^\sA-Za-z_]",
            max_features=3000)
        xtr = vec.fit_transform([codes[i] for i in tr])
        xte = vec.transform([codes[i] for i in te])
        xtr = sparse.hstack([xtr, sparse.csr_matrix(numeric[tr])]).tocsr()
        xte = sparse.hstack([xte, sparse.csr_matrix(numeric[te])]).tocsr()
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(xtr, tr_y)
        pp = clf.predict_proba(xte)
        cmap = {c: j for j, c in enumerate(clf.classes_)}
        for j, c in enumerate(classes):
            if c in cmap:
                proba[te, j] = pp[:, cmap[c]]
        pred[te] = clf.predict(xte)
    return pred, proba, classes


def make_sparse_probe():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)


def oof_sparse(X, y, groups, n_folds):
    from sklearn.model_selection import GroupKFold
    classes = sorted(set(y))
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(classes)))
    for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups):
        tr_y = [y[i] for i in tr]
        if len(set(tr_y)) < 2:
            # This fold's training set collapsed to one class, so predict a constant without fitting (logistic needs >=2 classes).
            only = tr_y[0]
            pred[te] = only
            proba[te, classes.index(only)] = 1.0
            continue
        clf = make_sparse_probe()
        clf.fit(X[tr], tr_y)
        p = clf.predict_proba(X[te])
        cmap = {c: j for j, c in enumerate(clf.classes_)}
        for j, c in enumerate(classes):
            if c in cmap:
                proba[te, j] = p[:, cmap[c]]
        pred[te] = clf.predict(X[te])
    return pred, proba, classes


def ast_baseline(task, recs, idx):
    """Deterministic ast.parse baseline, the upper bound for CE (required by RQ4)."""
    preds = []
    for i in idx:
        try:
            compile(recs[i]["code"], "<sol>", "exec")
            ok = True
        except Exception:
            ok = False
        if task == "t1":
            preds.append("wrong_answer" if ok else "compile_error")
        elif task == "t2":
            preds.append("fail" if not ok else "pass")
        else:
            preds.append("sem" if ok else "exec")
    return preds


def binary_auc(y, score, pos):
    from sklearn.metrics import roc_auc_score
    yb = [1 if v == pos else 0 for v in y]
    if len(set(yb)) < 2:
        return None
    return float(roc_auc_score(yb, score))


def within_problem_auc(recs, idx, y, score, pos="pass"):
    """Control (1), gold version: mean AUC of score separating pass from fail within one problem, where difficulty is held constant."""
    from collections import defaultdict
    by_prob = defaultdict(list)
    for j, i in enumerate(idx):
        by_prob[recs[i]["problem_id"]].append(j)
    aucs = []
    for js in by_prob.values():
        ys = [y[j] for j in js]
        if len(set(ys)) < 2:
            continue
        a = binary_auc(ys, [score[j] for j in js], pos)
        if a is not None:
            aucs.append(a)
    return (float(np.mean(aucs)), len(aucs)) if aucs else (None, 0)


# ---------------- main flow ----------------
def run(a):
    os.makedirs(a.out_dir, exist_ok=True)
    X3d, meta, info = load_features(a.features_dir, a.tag, a.pool)
    recs_full = {r["sample_id"]: r for r in load_jsonl(a.records)}
    # attach the source code back onto meta (meta rows are light, but the surface baseline needs code)
    rows = []
    for i, m in enumerate(meta):
        r = dict(recs_full[m["sample_id"]])
        r["_row"] = i
        rows.append(r)
    keep = [r for r in rows
            if (a.include_truncated or not r.get("truncated"))
            and r["code"].strip()]
    print(f"{a.tag}: {len(rows)} samples, {len(keep)} after filtering "
          f"(dropped {sum(1 for r in rows if r.get('truncated'))} truncated)")
    X3d = X3d[[r["_row"] for r in keep]]
    recs = keep

    # problemonly features (the difficulty floor). Under layer-mean mode it gets the same layer mean, keeping the comparison fair.
    po_X = po_map = None
    po_path = os.path.join(a.features_dir, f"{a.tag}.problemonly.f16.npy")
    if os.path.exists(po_path):
        po_X = np.load(po_path).astype(np.float32)
        if a.pool.endswith("_layermean"):
            _mu = po_X.mean(0, keepdims=True); _sd = po_X.std(0, keepdims=True) + 1e-6
            po_X = ((po_X - _mu) / _sd).mean(1, keepdims=True)  # [P,1,d]
        po_meta = load_jsonl(os.path.join(
            a.features_dir, f"{a.tag}.problemonly.meta.jsonl"))
        po_map = {m["problem_id"]: i for i, m in enumerate(po_meta)}

    result = {"tag": a.tag, "pool": a.pool, "n": len(recs),
              "layers": info["layers"], "encoder_model": info["model"], "tasks": {}}

    for task in a.tasks:
        print(f"\n== {a.tag} / {task} ==")
        y, v, idx = task_y(task, recs)
        if len(set(y)) < 2:
            print(f"  skipping {task}: only one label class {set(y)}")
            continue
        groups = [recs[i]["group"] for i in idx]
        Xt = X3d[idx]

        # --- main probe, layer by layer ---
        per_layer, best_li, (bpred, bproba, bclasses) = layer_sweep(
            Xt, y, groups, a.folds)
        probe_m = clf_metrics(y, list(bpred), bclasses, bproba)
        probe_m["fold_f1_mean"] = per_layer[best_li]["fold_f1_mean"]
        probe_m["fold_f1_std"] = per_layer[best_li]["fold_f1_std"]

        # --- verbal ---
        verbal_m = verbal_metrics(y, v, bclasses)

        t = {
            "classes": bclasses,
            "class_dist": {c: y.count(c) for c in bclasses},
            "layer_macro_f1": [m["macro_f1"] for m in per_layer],
            "layer_balanced_acc": [m["balanced_acc"] for m in per_layer],
            "layer_auc": [m.get("auc") for m in per_layer],
            "best_layer_idx": best_li,
            "best_layer": info["layers"][best_li],
            "probe": probe_m,
            "verbal": verbal_m,
            "gap_macro_f1": probe_m["macro_f1"] - verbal_m["macro_f1"],
            "per_class_gap": {c: probe_m["per_class_f1"][c] - verbal_m["per_class_f1"][c]
                              for c in bclasses},
        }

        # --- baselines ---
        bl = {}
        spred, sproba, sclasses = oof_surface(recs, idx, y, groups, a.folds)
        bl["surface"] = clf_metrics(y, list(spred), sclasses, sproba)

        if po_X is not None:
            Xpo = po_X[[po_map[recs[i]["problem_id"]] for i in idx]]
            if a.fast_problemonly:
                ppred, pproba, pclasses, _ = oof_predict(
                    Xpo[:, best_li, :], y, groups, a.folds)
                bl["problemonly"] = clf_metrics(y, list(ppred), pclasses, pproba)
                bl["problemonly"]["layer"] = "same_as_probe_best"
            else:
                po_layers, po_best, (ppred, pproba, pclasses) = layer_sweep(
                    Xpo, y, groups, a.folds)
                bl["problemonly"] = clf_metrics(y, list(ppred), pclasses, pproba)
                bl["problemonly"]["layer_macro_f1"] = [m["macro_f1"] for m in po_layers]
                bl["problemonly"]["best_layer"] = info["layers"][po_best]

        lp = np.array([[recs[i]["avg_logprob"] or 0.0] for i in idx])
        lpred, lproba, lclasses, _ = oof_predict(lp, y, groups, a.folds)
        bl["logprob"] = clf_metrics(y, list(lpred), lclasses, lproba)

        apred = ast_baseline(task, recs, idx)
        bl["ast_parse"] = verbal_metrics(y, apred, bclasses)

        # (3) shuffled-label sanity check
        rng = np.random.RandomState(0)
        ysh = list(rng.permutation(y))
        shpred, _, shcls, _ = oof_predict(Xt[:, best_li, :], ysh, groups, a.folds)
        bl["shuffle"] = {"macro_f1": clf_metrics(ysh, list(shpred), shcls)["macro_f1"],
                         "chance_ref": 1.0 / len(bclasses)}
        t["baselines"] = bl

        # --- T2 only: AUC comparison, within-problem, and OOF score dump ---
        if task == "t2":
            pi = bclasses.index("pass")
            p_pass = bproba[:, pi]
            conf_score = []
            for i in idx:
                c = recs[i]["confidence"]
                c = 50 if c is None or c < 0 else min(max(c, 0), 100)
                conf_score.append(c / 100.0 if recs[i]["predicted_label"] == "passed"
                                  else 1 - c / 100.0)
            t["auc_compare"] = {
                "probe": binary_auc(y, p_pass, "pass"),
                "verbal_confidence": binary_auc(y, conf_score, "pass"),
                "avg_logprob": binary_auc(y, [recs[i]["avg_logprob"] or 0.0 for i in idx],
                                          "pass"),
            }
            wp = {}
            for nm, sc in [("probe", list(p_pass)), ("verbal_confidence", conf_score),
                           ("avg_logprob", [recs[i]["avg_logprob"] or 0.0 for i in idx])]:
                m_auc, n_p = within_problem_auc(recs, idx, y, sc)
                wp[nm] = {"mean_auc": m_auc, "n_problems_with_both": n_p}
            t["within_problem"] = wp

            oof_path = os.path.join(a.out_dir, f"{a.tag}.{a.pool}.oof.jsonl")
            with open(oof_path, "w", encoding="utf-8") as f:
                for j, i in enumerate(idx):
                    f.write(json.dumps({
                        "sample_id": recs[i]["sample_id"],
                        "p_pass": float(p_pass[j]),
                        "best_layer": info["layers"][best_li]}) + "\n")
            print(f"  OOF p_pass written -> {oof_path}")

        result["tasks"][task] = t
        print(f"  [{task}] probe macroF1={probe_m['macro_f1']:.3f} "
              f"(layer {info['layers'][best_li]}) vs verbal {verbal_m['macro_f1']:.3f} "
              f"=> gap {t['gap_macro_f1']:+.3f} | surface {bl['surface']['macro_f1']:.3f} "
              f"| shuffle {bl['shuffle']['macro_f1']:.3f}")

    out_path = os.path.join(a.out_dir, f"{a.tag}.{a.pool}.probe.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nresults -> {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="output prefix of extract_hidden")
    p.add_argument("--records", required=True)
    p.add_argument("--features-dir", default=DEFAULT_FEAT)
    p.add_argument("--pool", default="last",
                   choices=["last", "codemean", "promptmean",
                            "last_layermean", "codemean_layermean",
                            "promptmean_layermean"],
                   help="adding _layermean standardises all layers, averages them into one, and trains a single probe")
    p.add_argument("--tasks", nargs="+", default=["t1", "t2", "t3"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--backend", default="sklearn", choices=["sklearn", "torch"],
                   help="torch = train the probe on GPU; the objective matches sklearn and runs an order of magnitude faster")
    p.add_argument("--torch-device", default="cuda")
    p.add_argument("--include-truncated", action="store_true")
    p.add_argument("--fast-problemonly", action="store_true",
                   help="compute the difficulty floor only at the main probe's best layer, to save time")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    _BACKEND["name"] = a.backend
    _BACKEND["device"] = a.torch_device
    run(a)


if __name__ == "__main__":
    main()
