"""
Extra runtime-error analyses on one (model, benchmark) cell, all from grouped out-of-fold readouts at one fixed layer.

  E1  incremental value: Surface vs Probe vs Surface+Probe (stacked) RE AUROC,
                            with the paired combined-minus-surface difference
  E3  rank-decision per outcome class: probe one-vs-rest AUROC and F1 against verbal F1,
                            for passed / runtime_error / wrong_answer / timeout (+ compile_error if present)
  E5  RE stratified by exception type (re-executed with the verbose sandbox):
                            probe AUROC of each type against all non-RE programs, plus verbal recall

CIs: bootstrap over problem/contest groups (the split unit). Needs the last-token features that
mut_probe.py / extract_hidden.py cached in --feat-dir.

Usage:
  python rq_re_extras.py --model Qwen/Qwen3-8B \
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl --data lcb
"""
import os
import re
import sys
import json
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import train_probes as TP   # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "re_extras")
DEFAULT_FEAT = os.path.expandvars("${SCRATCH_ROOT}/hidden")


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, s))


def f1(y, p):
    tp = np.sum(y & p); den = np.sum(y) + np.sum(p)
    return float(2 * tp / den) if den else np.nan


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stacked_oof(cols, y, groups, n_folds):
    """Second-level grouped-OOF logistic regression over first-level OOF scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    Z = np.column_stack([logit(c) for c in cols])
    out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_folds).split(Z, y, groups):
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Z[tr], y[tr])
        out[te] = clf.predict_proba(Z[te])[:, 1]
    return out


def boot_ci(fn, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    members = {g: np.flatnonzero(np.asarray(groups) == g) for g in uniq}
    est = fn(np.arange(len(groups)))
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))])
        draws.append(fn(idx))
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return est, lo, hi


EXC_RE = re.compile(r"^([A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit))\b", re.M)


def _verbose(args):
    import sandbox as SB
    code, item = args
    return SB.run_code_verbose(code, item)


def exception_type(detail):
    hits = EXC_RE.findall(detail or "")
    return hits[-1][0].split(".")[-1] if hits else "Other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--data", default="lcb")
    ap.add_argument("--feat-dir", default=DEFAULT_FEAT)
    ap.add_argument("--layer", type=int, default=None, help="default: the layer mut_probe chose (q3.json), else best OOF macro-F1")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-e5", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        import torch
        if torch.cuda.is_available():
            TP._BACKEND["name"] = "torch"
    except ImportError:
        pass

    stem = os.path.basename(a.records).replace(".records.jsonl", "")
    mt = a.model.replace("/", "_")
    tag = f"{mt}__{stem}"
    recs = [r for r in TP.load_jsonl(a.records) if not r.get("truncated") and r.get("code", "").strip()]
    X3, meta, info = TP.load_features(a.feat_dir, tag, "last")
    row = {m["sample_id"]: i for i, m in enumerate(meta)}
    X3 = X3[[row[r["sample_id"]] for r in recs]]
    y5 = [r["true_label"] for r in recs]
    groups = [r["group"] for r in recs]

    layer = a.layer
    q3 = os.path.join(os.path.dirname(__file__), "results", "mutations", f"{mt}__{stem}.q3.json")
    if layer is None and os.path.exists(q3):
        layer = json.load(open(q3))["layer"]
    if layer is None:
        _, li, _ = TP.layer_sweep(X3, y5, groups, a.folds)
        layer = info["layers"][li]
    li = info["layers"].index(layer)
    print(f"{tag}: {len(recs)} records, layer {layer}, dist {dict(Counter(y5))}", flush=True)

    # ---- grouped OOF readouts, shared by E1/E3/E5 ----
    pred, proba, classes, _ = TP.oof_predict(X3[:, li, :], y5, groups, a.folds)
    spred, sproba, sclasses = TP.oof_surface(recs, list(range(len(recs))), y5, groups, a.folds)
    assert sclasses == classes
    verbal = np.asarray([r["predicted_label"] for r in recs])
    Y = np.asarray(y5)
    res = {"model": a.model, "records": a.records, "layer": layer, "n": len(recs),
           "dist": dict(Counter(y5))}

    # ---- E1: incremental value of hidden states over surface, RE one-vs-rest and pass/fail ----
    e1 = {}
    for name, cls, sign in (("runtime_error", "runtime_error", 1), ("fail", "passed", -1)):
        yb = (Y == cls).astype(int) if sign > 0 else (Y != cls).astype(int)
        k = classes.index(cls)
        ps = proba[:, k] if sign > 0 else 1 - proba[:, k]
        ss = sproba[:, k] if sign > 0 else 1 - sproba[:, k]
        comb = stacked_oof([ps, ss], yb, groups, a.folds)

        def stat(idx, yb=yb, ps=ps, ss=ss, comb=comb):
            a_p, a_s, a_c = auroc(yb[idx], ps[idx]), auroc(yb[idx], ss[idx]), auroc(yb[idx], comb[idx])
            return [a_s, a_p, a_c, a_c - a_s, a_c - a_p, a_p - a_s]
        est, lo, hi = boot_ci(stat, groups, a.n_boot, a.seed)
        keys = ["surface", "probe", "surface+probe", "combined-surface", "combined-probe", "probe-surface"]
        e1[name] = {k: {"est": float(e), "ci": [float(l), float(h)]} for k, e, l, h in zip(keys, est, lo, hi)}
    res["E1_incremental"] = e1

    # ---- E3: rank-decision per class ----
    e3 = {}
    for cls in classes:
        if (Y == cls).sum() < 5:
            continue
        k = classes.index(cls)
        yb = Y == cls

        def stat(idx, k=k, yb=yb, cls=cls):
            return [auroc(yb[idx].astype(int), proba[idx, k]), f1(yb[idx], pred[idx] == cls),
                    auroc(yb[idx].astype(int), sproba[idx, k]), f1(yb[idx], verbal[idx] == cls),
                    float(np.mean(verbal[idx][yb[idx]] == cls)) if yb[idx].any() else np.nan]
        est, lo, hi = boot_ci(stat, groups, a.n_boot, a.seed)
        keys = ["probe_auroc", "probe_f1", "surface_auroc", "verbal_f1", "verbal_recall"]
        e3[cls] = {"n": int(yb.sum()), "prevalence": float(yb.mean()),
                   "verbal_pred_rate": float(np.mean(verbal == cls)),
                   **{k_: {"est": float(e), "ci": [float(l), float(h)]} for k_, e, l, h in zip(keys, est, lo, hi)}}
    res["E3_per_class"] = e3

    # ---- E5: RE by exception type ----
    if not a.skip_e5:
        import data_loaders as DS
        items = {it["id"]: it for it in DS.load_dataset_unified(a.data, None)}
        re_idx = [i for i, r in enumerate(recs) if r["true_label"] == "runtime_error"]
        print(f"E5: re-executing {len(re_idx)} RE programs for exception details", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            outs = list(ex.map(_verbose, [(recs[i]["code"], items[recs[i]["problem_id"]]) for i in re_idx],
                               chunksize=2))
        etype = {}
        for i, (lab, detail) in zip(re_idx, outs):
            etype[i] = exception_type(detail) if lab == "runtime_error" else f"(now {lab})"
        cnt = Counter(etype.values())
        k = classes.index("runtime_error")
        non_re = np.flatnonzero(Y != "runtime_error")
        e5 = {}
        for t, n in cnt.most_common():
            if n < 5:
                continue
            pos = np.asarray([i for i in re_idx if etype[i] == t])
            sub = np.concatenate([pos, non_re])
            yb = np.r_[np.ones(len(pos), int), np.zeros(len(non_re), int)]
            sg = [groups[i] for i in sub]

            def stat(idx, sub=sub, yb=yb, pos=pos):
                pi = sub[idx]
                pos_sel = pi[yb[idx] == 1]
                return [auroc(yb[idx], proba[pi, k]), auroc(yb[idx], sproba[pi, k]),
                        float(np.mean(verbal[pos_sel] == "runtime_error")) if len(pos_sel) else np.nan]
            est, lo, hi = boot_ci(stat, sg, a.n_boot, a.seed)
            e5[t] = {"n": int(n), **{k_: {"est": float(e), "ci": [float(l), float(h)]}
                                     for k_, e, l, h in zip(["probe_auroc", "surface_auroc", "verbal_recall"],
                                                            est, lo, hi)}}
        res["E5_exception_types"] = {"counts": dict(cnt), "strata": e5}
        with open(os.path.join(OUT_DIR, f"{tag}.re_exceptions.jsonl"), "w") as f:
            for i, (lab, detail) in zip(re_idx, outs):
                f.write(json.dumps({"sample_id": recs[i]["sample_id"], "type": etype[i],
                                    "detail": (detail or "")[-300:]}) + "\n")

    out = os.path.join(OUT_DIR, f"{tag}.re_extras.json")
    json.dump(res, open(out, "w"), indent=2)

    def fm(d):
        return f"{d['est']:.3f} [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]"
    print(f"\n=== {tag} | layer {layer} | n={len(recs)} ===")
    print("\n[E1] AUROC: surface / probe / surface+probe ; combined-surface ; probe-surface")
    for name, d in e1.items():
        print(f"  {name:14} {fm(d['surface'])}  {fm(d['probe'])}  {fm(d['surface+probe'])} ; "
              f"Δ {fm(d['combined-surface'])} ; {fm(d['probe-surface'])}")
    print("\n[E3] class (n, prev): probe AUROC | probe F1 | surface AUROC | verbal F1 | verbal recall")
    for cls, d in e3.items():
        print(f"  {cls:14} ({d['n']}, {d['prevalence']:.2f}): {fm(d['probe_auroc'])} | {fm(d['probe_f1'])} | "
              f"{fm(d['surface_auroc'])} | {fm(d['verbal_f1'])} | {fm(d['verbal_recall'])}")
    if "E5_exception_types" in res:
        print("\n[E5] RE exception type (n): probe AUROC vs non-RE | surface AUROC | verbal recall")
        for t, d in res["E5_exception_types"]["strata"].items():
            print(f"  {t:22} ({d['n']}): {fm(d['probe_auroc'])} | {fm(d['surface_auroc'])} | {fm(d['verbal_recall'])}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
