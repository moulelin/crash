"""
RQ4 (CPU): turn the probe into a zero-execution verifier.

Input: the OOF p_pass produced by train_probes (out of fold, no leakage) plus records.
  1. best-of-n candidate ranking: with k candidates per problem, each strategy picks one and pass@1 is compared across
     probe / verbal confidence / avg_logprob / random / oracle (the execution upper bound)
  2. sandbox admission: order by p_fail and send only the most dangerous top-b to the sandbox;
     report the execution-budget vs failing-code-recall curve and the budget needed for 95% recall.

Usage:
  python rq4_apply.py \
      --oof results/probes/{tag}.last.oof.jsonl \
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "rq4")


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def conf_score(r):
    c = r["confidence"]
    c = 50 if c is None or c < 0 else min(max(c, 0), 100)
    return c / 100.0 if r["predicted_label"] == "passed" else 1 - c / 100.0


def best_of_n(samples_by_prob, n_random=200, seed=0):
    """pass@1 per strategy. Only problems with k>=2 candidates are counted."""
    rng = np.random.RandomState(seed)
    stats = defaultdict(list)
    n_prob = 0
    for pid, ss in samples_by_prob.items():
        if len(ss) < 2:
            continue
        n_prob += 1
        passed = [s["true_label"] == "passed" for s in ss]
        stats["oracle"].append(1.0 if any(passed) else 0.0)
        stats["probe"].append(float(passed[int(np.argmax([s["p_pass"] for s in ss]))]))
        stats["verbal_confidence"].append(
            float(passed[int(np.argmax([conf_score(s) for s in ss]))]))
        stats["avg_logprob"].append(
            float(passed[int(np.argmax([s["avg_logprob"] or -1e9 for s in ss]))]))
        stats["random"].append(float(np.mean(
            [passed[rng.randint(len(ss))] for _ in range(n_random)])))
    return {k: float(np.mean(v)) for k, v in stats.items()}, n_prob


def sandbox_admission(samples, budgets):
    """Send to the sandbox in descending p_fail = 1 - p_pass order.
    Returns, per budget, the recall of failing code and the share of escaped failures over all samples."""
    ss = sorted(samples, key=lambda s: s["p_pass"])  # most dangerous first
    n = len(ss)
    n_fail = sum(1 for s in ss if s["true_label"] != "passed")
    curve = []
    for b in budgets:
        k = int(round(b * n))
        caught = sum(1 for s in ss[:k] if s["true_label"] != "passed")
        escaped = n_fail - caught
        curve.append({
            "budget": b,
            "fail_recall": caught / n_fail if n_fail else None,
            "escaped_fail_rate": escaped / n if n else None,
        })
    # smallest budget reaching 95% recall
    b95 = None
    for kk in range(1, n + 1):
        caught = sum(1 for s in ss[:kk] if s["true_label"] != "passed")
        if n_fail and caught / n_fail >= 0.95:
            b95 = kk / n
            break
    return curve, b95, n_fail / n if n else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof", required=True, help="the .oof.jsonl from train_probes")
    p.add_argument("--records", required=True)
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    oof = {r["sample_id"]: r["p_pass"] for r in load_jsonl(a.oof)}
    recs = [r for r in load_jsonl(a.records)
            if r["sample_id"] in oof and not r.get("truncated")]
    for r in recs:
        r["p_pass"] = oof[r["sample_id"]]
    print(f"{len(recs)} samples (with an OOF score and untruncated)")

    by_prob = defaultdict(list)
    for r in recs:
        by_prob[r["problem_id"]].append(r)

    bon, n_prob = best_of_n(by_prob)
    budgets = [round(b, 2) for b in np.arange(0.05, 1.0001, 0.05)]
    curve, b95, base_fail = sandbox_admission(recs, budgets)

    tag = os.path.basename(a.oof).replace(".oof.jsonl", "")
    result = {"tag": tag, "n_samples": len(recs),
              "best_of_n": {"n_problems": n_prob, "pass@1": bon},
              "sandbox_admission": {"base_fail_rate": base_fail,
                                    "budget_for_95pct_fail_recall": b95,
                                    "curve": curve}}
    out = os.path.join(a.out_dir, f"{tag}.rq4.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n== best-of-n pass@1 ({n_prob} problems) ==")
    for k in ["oracle", "probe", "verbal_confidence", "avg_logprob", "random"]:
        if k in bon:
            print(f"  {k:18} {bon[k]:.3f}")
    print(f"\n== sandbox admission == overall failure rate {base_fail:.1%}")
    print(f"  execution budget needed for 95% failure recall: {b95:.0%}" if b95 else "  too few failing samples")
    for c in curve[1::4]:
        print(f"  budget {c['budget']:.0%}: recall {c['fail_recall']:.1%}, "
              f"escaped failures {c['escaped_fail_rate']:.1%}")
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
