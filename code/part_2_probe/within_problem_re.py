"""Code-specific crash check using only within-problem comparisons.

The main probe split is grouped, so it prevents train/test leakage, but a
global score can still exploit that some problems are intrinsically more
crash-prone.  This analysis evaluates RE-vs-rest AUC separately within every
problem whose five candidates contain both outcomes, then averages problems
equally.  It consumes the already-saved out-of-fold RE probabilities and does
not refit or select a layer.
"""
import argparse
import glob
import json
import os

import numpy as np


HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def binary_auc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def interval(values, draws, seed):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return [float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5))]


def verbal_re_score(record):
    if record.get("predicted_label") != "runtime_error":
        return 0.0
    confidence = record.get("confidence")
    confidence = 50 if confidence is None or confidence < 0 else confidence
    return min(max(float(confidence), 0.0), 100.0) / 100.0


def analyze(oof_path, draws, seed):
    stem = os.path.basename(oof_path).replace(".last.oof_t1.jsonl", "")
    reader, author, data = stem.split("__")
    if reader != author:
        return None
    record_path = os.path.join(RESULTS, "records", f"{author}__{data}.records.jsonl")
    if not os.path.exists(record_path):
        return None
    records = {r["sample_id"]: r for r in load_jsonl(record_path)
               if not r.get("truncated")}
    groups = {}
    for row in load_jsonl(oof_path):
        record = records.get(row["sample_id"])
        if record is None:
            continue
        item = {
            "is_re": record["true_label"] == "runtime_error",
            "probe": float(row["p_runtime_error"]),
            "verbal": verbal_re_score(record),
            "neg_logprob": -float(record["avg_logprob"]),
        }
        groups.setdefault(record["problem_id"], []).append(item)

    per_problem = {name: [] for name in ("probe", "verbal", "neg_logprob")}
    for items in groups.values():
        labels = [item["is_re"] for item in items]
        if len(set(labels)) < 2:
            continue
        for name in per_problem:
            per_problem[name].append(binary_auc(labels, [item[name] for item in items]))

    metrics = {}
    for name, values in per_problem.items():
        metrics[name] = {
            "mean_auc": float(np.mean(values)),
            "ci95": interval(values, draws, seed),
        }
    return {
        "reader": reader,
        "data": data,
        "n_samples": sum(len(items) for items in groups.values()),
        "n_problems": len(groups),
        "n_mixed_problems": len(per_problem["probe"]),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=os.path.join(RESULTS, "within_re"))
    args = parser.parse_args()
    rows = []
    pattern = os.path.join(RESULTS, "probes", "*.last.oof_t1.jsonl")
    for path in sorted(glob.glob(pattern)):
        row = analyze(path, args.draws, args.seed)
        if row and (row["reader"].startswith("Qwen_Qwen3-") or
                    row["reader"].startswith("meta-llama_Llama-3")):
            rows.append(row)
            p = row["metrics"]["probe"]
            print(f"{row['reader']:42} {row['data']:12} "
                  f"mixed={row['n_mixed_problems']:3d} "
                  f"probe={p['mean_auc']:.3f} "
                  f"[{p['ci95'][0]:.3f},{p['ci95'][1]:.3f}]")
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "within_problem_re.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"draws": args.draws, "seed": args.seed, "cells": rows},
                  handle, indent=2)
    print(f"\nsummary -> {out}")


if __name__ == "__main__":
    main()
