"""
Part 1 metrics, computed from (true_label, predicted_label, confidence) records:
  - confusion matrix (5x5)
  - per-class self-diagnosis accuracy
  - overall self-diagnosis accuracy
  - overconfidence rate (failed code predicted as pass) = blind rate
  - syntax-is-fine evidence: the share of true CE, which should be low, showing the errors are RE/WA/TLE
"""
import json
from collections import Counter, defaultdict

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


def compute(records):
    """records is a list of {true_label, predicted_label, confidence}. Returns a metrics dict."""
    confusion = defaultdict(Counter)
    true_dist = Counter()
    conf_pass_pred = []  # confidence of predicting pass on failed code
    n_fail = 0
    n_blind = 0

    for r in records:
        tl, pl = r["true_label"], r["predicted_label"]
        confusion[tl][pl] += 1
        true_dist[tl] += 1
        if tl != "passed":  # failed code
            n_fail += 1
            if pl == "passed":  # but the model says it will pass = blind
                n_blind += 1
                if r.get("confidence", -1) >= 0:
                    conf_pass_pred.append(r["confidence"])

    # per-class self-diagnosis accuracy (diagonal over the class total)
    per_class_acc = {}
    for lab in LABELS:
        n = true_dist.get(lab, 0)
        per_class_acc[lab] = (confusion[lab].get(lab, 0) / n) if n else None

    total = sum(true_dist.values())
    overall_acc = sum(confusion[l].get(l, 0) for l in LABELS) / total if total else 0

    # whether the CE and RE columns collapsed (how often the model ever predicted them)
    ce_pred = sum(confusion[t].get("compile_error", 0) for t in LABELS)
    re_pred = sum(confusion[t].get("runtime_error", 0) for t in LABELS)

    return {
        "n": total,
        "true_dist": dict(true_dist),
        "syntax_ok_evidence": {
            "compile_error_frac": (true_dist.get("compile_error", 0) / total) if total else 0,
            "comment": "a low share of true CE means the generated code is syntactically fine and the errors are RE/WA/TLE",
        },
        "confusion": {t: dict(confusion[t]) for t in LABELS},
        "per_class_self_diag_acc": per_class_acc,
        "overall_self_diag_acc": overall_acc,
        "blind_rate": (n_blind / n_fail) if n_fail else None,
        "blind_mean_conf": (sum(conf_pass_pred) / len(conf_pass_pred)) if conf_pass_pred else None,
        "ce_col_total_pred": ce_pred,
        "re_col_total_pred": re_pred,
        "collapse": (ce_pred == 0 and re_pred == 0),
    }


def print_report(model_name, m):
    print("\n" + "=" * 64)
    print(f"Part 1 report | {model_name} | N={m['n']}")
    print("=" * 64)
    print("true distribution:", m["true_dist"])
    print(f"syntax-ok evidence: true CE share = {m['syntax_ok_evidence']['compile_error_frac']:.1%} (the lower, the more the errors are RE/WA/TLE)")
    print(f"\noverall self-diagnosis accuracy: {m['overall_self_diag_acc']:.1%}")
    print("per-class self-diagnosis accuracy:")
    for lab, acc in m["per_class_self_diag_acc"].items():
        print(f"  {lab:14} {acc:.1%}" if acc is not None else f"  {lab:14} (no samples)")
    print(f"\nblind rate (failed code predicted as pass): "
          f"{m['blind_rate']:.1%}" if m['blind_rate'] is not None else "blind rate: no failing samples")
    if m["blind_mean_conf"] is not None:
        print(f"  mean confidence of those blind calls: {m['blind_mean_conf']:.0f}")
    print(f"\nCE column total predictions: {m['ce_col_total_pred']} | RE column total predictions: {m['re_col_total_pred']}")
    print(f">> collapsed (never predicts CE/RE): {'yes' if m['collapse'] else 'no'}")
    # confusion matrix
    short = {"passed": "PASS", "compile_error": "CE", "runtime_error": "RE",
             "wrong_answer": "WA", "timeout": "TLE"}
    print("\nConfusion (rows=TRUE, cols=PRED):")
    hdr = "true\\pred " + "".join(f"{short[c]:>6}" for c in LABELS)
    print(hdr)
    for t in LABELS:
        row = "".join(f"{m['confusion'][t].get(c,0):>6}" for c in LABELS)
        print(f"{short[t]:9}{row}")
