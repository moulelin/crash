"""Test whether the verbal failure is crash-specific or failure-subtype confusion.

The paper reports per-class RE F1 near zero and reads it as a runtime-error gap.  But the
verbal channel maps almost every crash to wrong_answer, which is still a failure
prediction.  If the collapsed pass/fail decision is fine, the phenomenon is not
"the model cannot see that its code breaks" but "the model cannot name which way
it breaks", and the framing has to change accordingly.

Per cell this reports
  binary        pass/fail verbal F1, balanced accuracy, and the fail-class recall
  said_fail     of the true crashes the model called a failure, how many it named
  within_fail   verbal accuracy on the RE-vs-WA contrast restricted to true
                failures of those two classes, against the majority-class rate
  marginals     true vs said label distribution, to show whether the report is
                simply the modal failure label
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def run(rec_path, a):
    recs = [r for r in load_jsonl(rec_path)
            if not r.get("truncated") and r["code"].strip()]
    if not recs:
        return None
    y = [r["true_label"] for r in recs]
    v = [r["predicted_label"] for r in recs]

    yb = ["pass" if t == "passed" else "fail" for t in y]
    # An unparsed diagnosis raises no alarm, so for the warning-system reading it
    # counts as "not a failure prediction".  Its rate is reported separately.
    raw_vb = ["pass" if p == "passed" else ("fail" if p in LABELS else "unparsed")
              for p in v]
    vb = ["fail" if p == "fail" else "pass" for p in raw_vb]
    n_unparsed = sum(1 for p in raw_vb if p == "unparsed")

    crash = [i for i, t in enumerate(y) if t == "runtime_error"]
    crash_called_fail = sum(1 for i in crash if vb[i] == "fail")
    crash_named = sum(1 for i in crash if v[i] == "runtime_error")

    pair = [i for i, t in enumerate(y)
            if t in ("runtime_error", "wrong_answer")
            and v[i] in ("runtime_error", "wrong_answer")]
    within = (sum(1 for i in pair if y[i] == v[i]) / len(pair)) if pair else None
    if pair:
        c = Counter(y[i] for i in pair)
        majority = max(c.values()) / len(pair)
    else:
        majority = None

    out = {
        "cell": os.path.basename(rec_path).replace(".records.jsonl", ""),
        "n": len(recs),
        "binary": {
            "fail_f1": float(f1_score(yb, vb, pos_label="fail", labels=["fail", "pass"],
                                      average="binary", zero_division=0)),
            "macro_f1": float(f1_score(yb, vb, labels=["fail", "pass"],
                                       average="macro", zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(yb, vb)),
            "fail_recall": float(np.mean([vb[i] == "fail" for i, t in enumerate(yb)
                                          if t == "fail"])),
            "fail_prevalence": float(np.mean([t == "fail" for t in yb])),
            "n_unparsed": n_unparsed,
        },
        "said_fail": {
            "n_crash": len(crash),
            "crash_called_failure": crash_called_fail,
            "crash_called_failure_rate": crash_called_fail / len(crash) if crash else None,
            "crash_named_runtime_error": crash_named,
            "crash_named_rate": crash_named / len(crash) if crash else None,
        },
        "within_fail_re_vs_wa": {
            "n": len(pair), "accuracy": within, "majority_rate": majority,
        },
        "marginals": {
            "true": {k: int(vc) for k, vc in Counter(y).items()},
            "said": {k: int(vc) for k, vc in Counter(v).items()},
        },
    }
    b, s = out["binary"], out["said_fail"]
    print(f"DONE {out['cell']:<62} failF1={b['fail_f1']:.3f} "
          f"failRec={b['fail_recall']:.3f} "
          f"crash->failure={s['crash_called_failure_rate'] or 0:.3f} "
          f"crash->named={s['crash_named_rate'] or 0:.3f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record-dir", default="results/relabel_stdio")
    p.add_argument("--fallback-dir", default="results/records")
    p.add_argument("--out", default="results/robustness/subtype_confusion.json")
    a = p.parse_args()

    paths = sorted(glob.glob(os.path.join(a.record_dir, "*.records.jsonl")))
    have = {os.path.basename(x) for x in paths}
    for x in sorted(glob.glob(os.path.join(a.fallback_dir, "*.records.jsonl"))):
        if os.path.basename(x) not in have:
            paths.append(x)

    res = [r for r in (run(p_, a) for p_ in sorted(paths)) if r]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\n{len(res)} cells -> {a.out}")


if __name__ == "__main__":
    main()
