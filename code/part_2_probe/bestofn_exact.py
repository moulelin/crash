"""Recompute the paper's full-set best-of-n table with exact tie handling.

This analysis consumes the existing T2 (pass/fail) out-of-fold probabilities
and generation records.  It does not execute code or fit a model.  Every
selector is evaluated on all problems with at least two retained candidates.
For tied maximum scores, pass@1 is the exact expectation under a uniform
random choice among the tied candidates.  Confidence scores are discrete, so
this matters particularly for the verbal selector.

The pooled estimand gives each of the 20 model--benchmark cells equal weight.
Its confidence interval is a stratified, paired problem bootstrap: problems
are resampled within each cell and the 20 resampled cell means are averaged.

Usage (from part_2_probe):
  python3 bestofn_exact.py
  python3 bestofn_exact.py --bootstrap 10000 --seed 0 \
      --out results/bon/bestofn_exact.json
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np


HERE = os.path.dirname(__file__)
RECORD_DIR = os.path.join(HERE, "results", "records")
PROBE_DIR = os.path.join(HERE, "results", "probes")

MODELS = [
    "Qwen_Qwen3-0.6B",
    "Qwen_Qwen3-1.7B",
    "Qwen_Qwen3-4B",
    "Qwen_Qwen3-8B",
    "Qwen_Qwen3-14B",
    "Qwen_Qwen3-32B",
    "meta-llama_Llama-3.2-1B-Instruct",
    "meta-llama_Llama-3.2-3B-Instruct",
    "meta-llama_Llama-3.1-8B-Instruct",
    "meta-llama_Llama-3.3-70B-Instruct",
]
BENCHMARKS = ["lcb", "codeforces"]
STRATEGIES = ["random", "verbal", "logprob", "probe", "oracle"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def verbal_pass_score(record):
    confidence = record.get("confidence")
    if confidence is None or confidence < 0:
        confidence = 50
    confidence = min(max(float(confidence), 0.0), 100.0) / 100.0
    return confidence if record.get("predicted_label") == "passed" else 1.0 - confidence


def expected_at_max(values, scores):
    """Exact expectation under a uniform tie-break at the maximum score."""
    values = np.asarray(values, dtype=float)
    scores = np.asarray(scores, dtype=float)
    maximum = np.max(scores)
    tied = np.isclose(scores, maximum, rtol=0.0, atol=1e-12)
    return float(np.mean(values[tied]))


def problem_rows(model, benchmark, record_dir, probe_dir):
    tag = f"{model}__{model}__{benchmark}"
    record_path = os.path.join(record_dir, f"{model}__{benchmark}.records.jsonl")
    oof_path = os.path.join(probe_dir, f"{tag}.last.oof.jsonl")
    probabilities = {row["sample_id"]: float(row["p_pass"])
                     for row in load_jsonl(oof_path)}
    by_problem = defaultdict(list)
    for record in load_jsonl(record_path):
        sample_id = record["sample_id"]
        if (sample_id not in probabilities or record.get("truncated") or
                not record.get("code", "").strip()):
            continue
        record = dict(record)
        record["p_pass"] = probabilities[sample_id]
        by_problem[record["problem_id"]].append(record)

    rows = []
    for problem_id, candidates in by_problem.items():
        if len(candidates) < 2:
            continue
        passed = np.asarray([r["true_label"] == "passed" for r in candidates],
                            dtype=float)
        logprob = [r["avg_logprob"] if r.get("avg_logprob") is not None
                   else -np.inf for r in candidates]
        outcomes = {
            "random": float(np.mean(passed)),
            "verbal": expected_at_max(
                passed, [verbal_pass_score(r) for r in candidates]),
            "logprob": expected_at_max(passed, logprob),
            "probe": expected_at_max(
                passed, [r["p_pass"] for r in candidates]),
            "oracle": float(np.any(passed)),
        }
        rows.append({"problem_id": problem_id,
                     "n_candidates": len(candidates),
                     "outcomes": outcomes})
    return tag, record_path, oof_path, rows


def paired_interval(differences, bootstrap, seed):
    differences = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences),
                           size=(bootstrap, len(differences)))
    samples = differences[indices].mean(axis=1)
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def cell_summary(model, benchmark, bootstrap, seed, record_dir, probe_dir):
    tag, record_path, oof_path, rows = problem_rows(
        model, benchmark, record_dir, probe_dir)
    matrix = {strategy: np.asarray(
        [row["outcomes"][strategy] for row in rows], dtype=float)
        for strategy in STRATEGIES}
    pass_at_1 = {strategy: float(np.mean(values))
                 for strategy, values in matrix.items()}
    comparisons = {}
    for name, baseline in (("probe_minus_verbal", "verbal"),
                           ("probe_minus_logprob", "logprob")):
        differences = matrix["probe"] - matrix[baseline]
        comparisons[name] = {
            "delta": float(np.mean(differences)),
            "ci95": paired_interval(differences, bootstrap, seed),
        }
    return {
        "model": model,
        "benchmark": benchmark,
        "tag": tag,
        "n_problems": len(rows),
        "record_path": os.path.relpath(record_path, HERE),
        "oof_path": os.path.relpath(oof_path, HERE),
        "pass_at_1": pass_at_1,
        "comparisons": comparisons,
        "problem_rows": rows,
    }


def stratified_pooled(cells, comparison, bootstrap, seed):
    baseline = {"probe_minus_verbal": "verbal",
                "probe_minus_logprob": "logprob"}[comparison]
    differences = []
    for cell in cells:
        differences.append(np.asarray([
            row["outcomes"]["probe"] - row["outcomes"][baseline]
            for row in cell["problem_rows"]], dtype=float))
    cell_means = np.asarray([values.mean() for values in differences])
    rng = np.random.default_rng(seed)
    boot = np.empty(bootstrap, dtype=float)
    for draw in range(bootstrap):
        boot[draw] = np.mean([
            values[rng.integers(0, len(values), size=len(values))].mean()
            for values in differences
        ])
    eps = 1e-12
    return {
        "delta": float(cell_means.mean()),
        "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "wins_ties_losses": {
            "wins": int(np.sum(cell_means > eps)),
            "ties": int(np.sum(np.abs(cell_means) <= eps)),
            "losses": int(np.sum(cell_means < -eps)),
        },
    }


def print_rows(cells):
    models = [m for m in MODELS if any(c["model"] == m for c in cells)]
    benchmarks = [b for b in BENCHMARKS + ["bigcodebench"]
                  if any(c["benchmark"] == b for c in cells)]
    for model in models:
        pair = {cell["benchmark"]: cell for cell in cells
                if cell["model"] == model}
        pieces = []
        for benchmark in benchmarks:
            cell = pair[benchmark]
            p = cell["pass_at_1"]
            d = cell["comparisons"]["probe_minus_verbal"]
            pieces.append(
                f"{benchmark}: n={cell['n_problems']} "
                f"R={100*p['random']:.2f} V={100*p['verbal']:.2f} "
                f"LP={100*p['logprob']:.2f} P={100*p['probe']:.2f} "
                f"O={100*p['oracle']:.2f} D={100*d['delta']:+.2f} "
                f"[{100*d['ci95'][0]:+.2f},{100*d['ci95'][1]:+.2f}]")
        print(f"{model:43}  " + " | ".join(pieces))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record-dir", default=RECORD_DIR)
    parser.add_argument("--probe-dir", default=PROBE_DIR)
    parser.add_argument(
        "--out", default=os.path.join(HERE, "results", "bon",
                                       "bestofn_exact.json"))
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS,
                        help="defaults to the two published benchmarks; pass "
                             "bigcodebench once its t2 OOF scores exist")
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()

    record_dir = os.path.abspath(args.record_dir)
    probe_dir = os.path.abspath(args.probe_dir)
    cells = [cell_summary(model, benchmark, args.bootstrap, args.seed,
                          record_dir, probe_dir)
             for model in args.models for benchmark in args.benchmarks]
    pooled = {
        comparison: stratified_pooled(cells, comparison, args.bootstrap, args.seed)
        for comparison in ("probe_minus_verbal", "probe_minus_logprob")
    }
    result = {
        "schema_version": 1,
        "estimand": "all problems with at least two retained candidates; cells equally weighted when pooled",
        "tie_break": "exact expectation under uniform choice among maximum-score ties",
        "probe": "T2 pass/fail adaptive-layer grouped out-of-fold p_pass",
        "bootstrap": {"unit": "problem", "paired": True,
                      "stratified_by_cell": True, "draws": args.bootstrap,
                      "seed": args.seed},
        "record_dir": record_dir,
        "probe_dir": probe_dir,
        "cells": cells,
        "pooled": pooled,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print_rows(cells)
    print("\nPooled (equal-cell, stratified problem bootstrap):")
    for name, values in pooled.items():
        ci = values["ci95"]
        wtl = values["wins_ties_losses"]
        print(f"  {name}: {100*values['delta']:+.3f} "
              f"[{100*ci[0]:+.3f},{100*ci[1]:+.3f}] points; "
              f"W/T/L={wtl['wins']}/{wtl['ties']}/{wtl['losses']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
