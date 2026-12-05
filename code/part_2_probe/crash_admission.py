"""
RQ4 addendum: the crash-targeted sandbox admission curve (\\pending{crash-targeted sandbox admission}).

Unlike the generic admission of rq4_apply.py (ordered by p_fail), this orders the sandbox queue by the t1
probe's runtime_error class probability p_RE, answering the question the paper promises directly:
  when only crashes matter, how much execution does the probe's RE score save as an admission gate?

Generation, sandbox, and hidden-state extraction are not rerun (that GPU work is already done). This is pure CPU work:
  1. read t1's best layer from the stored {tag}.{pool}.probe.json;
  2. load that layer's hidden states and recompute the t1 5-class probabilities under exactly the paper's
     grouped OOF (one layer x 5 folds, seconds to minutes), taking the runtime_error column as p_RE (no leakage);
  3. compute the execution-budget vs crash-recall curve ordered by p_RE, against verbal, oracle, and random;
  4. dump p_RE to {tag}.{pool}.oof_t1.jsonl along the way, for reuse.

Usage (single tag):
  python crash_admission.py \\
      --tag Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb \\
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl

  # faster for large models: --backend torch (same objective as sklearn, numerically identical)
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_probes as tp  # reuse load_features / oof_predict / task_y / load_jsonl

CRASH = "runtime_error"
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "rq4")
PROBE_DIR = os.path.join(os.path.dirname(__file__), "results", "probes")


def verbal_crash_score(r):
    """Verbal crash score, nonzero only when the model explicitly says runtime_error, otherwise 0.
    The model almost never says RE, so this baseline is essentially random, which is exactly the point of the comparison."""
    if r.get("predicted_label") != CRASH:
        return 0.0
    c = r.get("confidence")
    c = 50 if c is None or c < 0 else min(max(c, 0), 100)
    return c / 100.0


def admission_curve(samples, budgets, score, seed=0):
    """Send to the sandbox in descending score order (the most crash-like first).
    Returns (curve, b95), the crash recall at each budget and the smallest budget reaching 95% recall.
    A score of None falls back to random, whose expected recall equals the budget."""
    n = len(samples)
    n_crash = sum(1 for s in samples if s["true_label"] == CRASH)
    if score is None:  # random: expected recall equals the budget, given analytically
        curve = [{"budget": b, "crash_recall": (b if n_crash else None)} for b in budgets]
        return curve, (0.95 if n_crash else None)
    rng = np.random.RandomState(seed)
    # add a tiny random jitter so ties break fairly (which matters most when the verbal baseline gives many zeros)
    keyed = sorted(samples,
                   key=lambda s: score(s) + 1e-9 * rng.rand(),
                   reverse=True)
    curve, b95 = [], None
    for b in budgets:
        k = int(round(b * n))
        caught = sum(1 for s in keyed[:k] if s["true_label"] == CRASH)
        curve.append({"budget": b,
                      "crash_recall": (caught / n_crash if n_crash else None)})
    for kk in range(1, n + 1):
        caught = sum(1 for s in keyed[:kk] if s["true_label"] == CRASH)
        if n_crash and caught / n_crash >= 0.95:
            b95 = kk / n
            break
    return curve, b95


def oracle_curve(n, n_crash, budgets):
    """Upper bound with every crash ordered first. At budget b the recall is min(1, round(b*n)/n_crash)."""
    return [{"budget": b,
             "crash_recall": (min(1.0, round(b * n) / n_crash) if n_crash else None)}
            for b in budgets]


def recompute_re_oof(a, best_li):
    """Recompute p_RE at t1's best layer under the paper's own grouped OOF (no leakage).
    Returns recs (filtered and aligned with the OOF) and p_re[N]."""
    X3d, meta, info = tp.load_features(a.features_dir, a.tag, a.pool)
    recs_full = {r["sample_id"]: r for r in tp.load_jsonl(a.records)}
    rows = []
    for i, m in enumerate(meta):
        r = dict(recs_full[m["sample_id"]])
        r["_row"] = i
        rows.append(r)
    keep = [r for r in rows
            if (a.include_truncated or not r.get("truncated")) and r["code"].strip()]
    X3d = X3d[[r["_row"] for r in keep]]
    recs = keep

    y, _v, idx = tp.task_y("t1", recs)              # t1: idx covers everything
    groups = [recs[i]["group"] for i in idx]
    Xlayer = X3d[idx][:, best_li, :]
    pred, proba, classes, _f1 = tp.oof_predict(Xlayer, y, groups, a.folds)
    re_col = classes.index(CRASH)
    p_re = proba[:, re_col]
    for j, i in enumerate(idx):
        recs[i]["p_re"] = float(p_re[j])
    return [recs[i] for i in idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="output prefix of extract_hidden, same as train_probes")
    p.add_argument("--records", required=True)
    p.add_argument("--features-dir", default=tp.DEFAULT_FEAT)
    p.add_argument("--pool", default="last")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--backend", default="sklearn", choices=["sklearn", "torch"])
    p.add_argument("--torch-device", default="cuda")
    p.add_argument("--include-truncated", action="store_true")
    p.add_argument("--probe-json", default=None,
                   help="defaults to results/probes/{tag}.{pool}.probe.json")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    tp._BACKEND["name"] = a.backend
    tp._BACKEND["device"] = a.torch_device
    os.makedirs(a.out_dir, exist_ok=True)

    # 1. take t1's best layer from the stored probe.json (the same layer the paper reports)
    pj = a.probe_json or os.path.join(PROBE_DIR, f"{a.tag}.{a.pool}.probe.json")
    t1 = json.load(open(pj, encoding="utf-8"))["tasks"]["t1"]
    best_li = t1["best_layer_idx"]
    print(f"{a.tag}: t1 best layer idx={best_li} (layer {t1['best_layer']}), "
          f"reported probe RE F1={t1['probe']['per_class_f1'].get(CRASH):.3f}")

    # 2. recompute p_RE at that layer (leakage-free OOF)
    samples = recompute_re_oof(a, best_li)
    for r in samples:
        r["_verbal_crash"] = verbal_crash_score(r)
    n = len(samples)
    n_crash = sum(1 for s in samples if s["true_label"] == CRASH)
    print(f"  {n} samples, {n_crash} true crashes (base rate {n_crash / n:.1%})")

    # store p_RE for reuse
    oof_t1 = os.path.join(PROBE_DIR, f"{a.tag}.{a.pool}.oof_t1.jsonl")
    with open(oof_t1, "w", encoding="utf-8") as f:
        for r in samples:
            f.write(json.dumps({"sample_id": r["sample_id"],
                                "p_runtime_error": r["p_re"],
                                "best_layer": t1["best_layer"]}) + "\n")

    # 3. admission curve
    budgets = [round(b, 2) for b in np.arange(0.05, 1.0001, 0.05)]
    probe_c, probe_b95 = admission_curve(samples, budgets, lambda s: s["p_re"])
    verbal_c, verbal_b95 = admission_curve(samples, budgets, lambda s: s["_verbal_crash"])
    rand_c, rand_b95 = admission_curve(samples, budgets, None)
    orac_c = oracle_curve(n, n_crash, budgets)

    result = {
        "tag": a.tag, "n_samples": n, "n_crash": n_crash,
        "base_crash_rate": (n_crash / n if n else None),
        "budget_for_95pct_crash_recall": {
            "probe_re": probe_b95, "verbal": verbal_b95,
            "random": rand_b95, "oracle": (n_crash / n if n_crash else None)},
        "curve": {
            "budget": budgets,
            "probe_re": [c["crash_recall"] for c in probe_c],
            "verbal": [c["crash_recall"] for c in verbal_c],
            "oracle": [c["crash_recall"] for c in orac_c],
            "random": [c["crash_recall"] for c in rand_c]},
    }
    out = os.path.join(a.out_dir, f"{a.tag}.{a.pool}.crash_admission.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 4. print
    print(f"\n== crash-targeted sandbox admission (ordered by p_RE) ==")
    print(f"  execution budget needed to reach 95% crash recall:")
    for k in ["probe_re", "verbal", "random"]:
        b = result["budget_for_95pct_crash_recall"][k]
        print(f"    {k:10} {b:.0%}" if b is not None else f"    {k:10} n/a")
    print(f"  curve (budget -> crash recall for probe / verbal / random / oracle):")
    for i in range(1, len(budgets), 3):
        b = budgets[i]
        print(f"    {b:.0%}: "
              f"{result['curve']['probe_re'][i]:.1%} / "
              f"{result['curve']['verbal'][i]:.1%} / "
              f"{result['curve']['random'][i]:.1%} / "
              f"{result['curve']['oracle'][i]:.1%}")
    print(f"\n  p_RE OOF -> {oof_t1}")
    print(f"  results  -> {out}")


if __name__ == "__main__":
    main()
