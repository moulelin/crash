"""Shared-cluster inference for the probe--surface AUROC contrast.

This is a rescore of the released OOF arrays written by
``rq_baseline_re_auc.py``; it trains no model.  Within each benchmark, every
checkpoint receives the same bootstrap draw.  The cluster is a problem on
LiveCodeBench/BigCodeBench and a whole contest on Codeforces.  Statistics are
equal-weighted means of cellwise AUROC differences, first within benchmark and
then across all 30 cells.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


class WeightedAUC:
    """AUROC for a fixed score vector under per-row multiplicities."""

    def __init__(self, y, score):
        order = np.argsort(score, kind="mergesort")
        values = np.asarray(score)[order]
        self.y = np.asarray(y, dtype=np.int8)[order]
        self.order = order
        starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
        self.bounds = np.r_[starts, len(values)]

    def __call__(self, multiplicity):
        mult = multiplicity[self.order]
        pos = mult * self.y
        neg = mult * (1 - self.y)
        grouped_pos = np.add.reduceat(pos, self.bounds[:-1])
        grouped_neg = np.add.reduceat(neg, self.bounds[:-1])
        n_pos, n_neg = grouped_pos.sum(), grouped_neg.sum()
        if n_pos == 0 or n_neg == 0:
            return np.nan
        below = np.r_[0.0, np.cumsum(grouped_neg)[:-1]]
        return float((grouped_pos * (below + 0.5 * grouped_neg)).sum()
                     / (n_pos * n_neg))


def benchmark_from_path(path):
    stem = os.path.basename(path).replace(".re_scores.npz", "")
    return stem.rsplit("__", 1)[-1]


def load_cells(directory):
    cells = []
    for path in sorted(glob.glob(os.path.join(directory, "*.re_scores.npz"))):
        data = np.load(path, allow_pickle=True)
        if "surface" not in data.files:
            continue
        groups = np.asarray(data["groups"], dtype=str)
        unique, inverse = np.unique(groups, return_inverse=True)
        cells.append({
            "name": os.path.basename(path).replace(".re_scores.npz", ""),
            "benchmark": benchmark_from_path(path),
            "groups": unique,
            "group_index": inverse,
            "probe": WeightedAUC(data["y"], data["probe"]),
            "surface": WeightedAUC(data["y"], data["surface"]),
        })
    return cells


def cell_delta(cell, draw_counts):
    counts = np.asarray([draw_counts.get(group, 0) for group in cell["groups"]],
                        dtype=np.float64)
    multiplicity = counts[cell["group_index"]]
    return cell["probe"](multiplicity) - cell["surface"](multiplicity)


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "delta": float(values[0]),
        "ci95": [float(x) for x in np.percentile(values[1:], [2.5, 97.5])],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results/robustness/baseline_re_auc")
    parser.add_argument("--out", default="results/robustness/probe_surface_pooled.json")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cells = load_cells(args.dir)
    by_benchmark = defaultdict(list)
    for cell in cells:
        by_benchmark[cell["benchmark"]].append(cell)
    universes = {
        benchmark: np.asarray(sorted({g for cell in benchmark_cells
                                      for g in cell["groups"]}), dtype=object)
        for benchmark, benchmark_cells in by_benchmark.items()
    }

    rng = np.random.default_rng(args.seed)
    traces = {benchmark: [] for benchmark in by_benchmark}
    traces["pooled"] = []
    for iteration in range(args.n_boot + 1):
        benchmark_values = {}
        all_cells = []
        for benchmark, benchmark_cells in by_benchmark.items():
            universe = universes[benchmark]
            if iteration == 0:
                counts = {group: 1 for group in universe}
            else:
                sampled = universe[rng.integers(0, len(universe), len(universe))]
                names, multiplicities = np.unique(sampled, return_counts=True)
                counts = dict(zip(names, multiplicities))
            deltas = [cell_delta(cell, counts) for cell in benchmark_cells]
            deltas = [value for value in deltas if np.isfinite(value)]
            benchmark_values[benchmark] = float(np.mean(deltas))
            all_cells.extend(deltas)
        for benchmark, value in benchmark_values.items():
            traces[benchmark].append(value)
        traces["pooled"].append(float(np.mean(all_cells)))

    units = {"lcb": "problem", "codeforces": "contest",
             "bigcodebench": "problem"}
    result = {
        "source": os.path.join(args.dir, "*.re_scores.npz"),
        "n_cells": len(cells),
        "draws": args.n_boot,
        "seed": args.seed,
        "cell_weighting": "equal",
        "shared_draw": "one draw per benchmark reused across checkpoints",
        "cluster_units": units,
        "benchmark": {key: summarize(value) for key, value in traces.items()
                      if key != "pooled"},
        "pooled": summarize(traces["pooled"]),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
