"""Shared-cluster aggregate inference for Probe minus Surface RE AUROC.

This is a post-hoc complement to the cellwise paired intervals.  Within each
benchmark, every bootstrap replicate resamples the union of task groups once
and applies those multiplicities to all ten Qwen/Llama checkpoints.  The
estimand is the unweighted mean of the ten checkpoint-level AUROC differences.
The pooled estimand averages the three benchmark means.  Missing retained-task
groups in a cell simply contribute no rows to that cell, matching the paper's
best-of-n pooled-bootstrap convention.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "results" / "robustness" / "baseline_re_auc"
OUT = ROOT / "results" / "paper" / "aggregate_probe_surface.json"
BENCHMARKS = ("lcb", "codeforces", "bigcodebench")
B = 10_000
SEED = 2028
CHUNK = 100


class VectorWeightedAUC:
    """AUROC for batches of cluster multiplicities with fixed labels/scores."""

    def __init__(self, y, score, group_index):
        order = np.argsort(score, kind="mergesort")
        sorted_score = np.asarray(score)[order]
        self.y = np.asarray(y, dtype=np.float64)[order]
        self.group_index = np.asarray(group_index)[order]
        self.starts = np.flatnonzero(
            np.r_[True, sorted_score[1:] != sorted_score[:-1]])

    def __call__(self, group_counts):
        mult = group_counts[:, self.group_index]
        pos = mult * self.y
        neg = mult * (1.0 - self.y)
        grouped_pos = np.add.reduceat(pos, self.starts, axis=1)
        grouped_neg = np.add.reduceat(neg, self.starts, axis=1)
        n_pos = grouped_pos.sum(axis=1)
        n_neg = grouped_neg.sum(axis=1)
        below = np.cumsum(grouped_neg, axis=1) - grouped_neg
        numer = np.sum(grouped_pos * (below + 0.5 * grouped_neg), axis=1)
        return np.divide(
            numer,
            n_pos * n_neg,
            out=np.full(len(group_counts), np.nan),
            where=(n_pos > 0) & (n_neg > 0),
        )


def load_cells(benchmark):
    suffix = f"__{benchmark}.re_scores.npz"
    paths = sorted(p for p in SCORES.glob("*.re_scores.npz")
                   if p.name.endswith(suffix))
    raw = []
    for path in paths:
        data = np.load(path, allow_pickle=True)
        raw.append({
            "file": path.name,
            "y": data["y"],
            "groups": data["groups"].astype(str),
            "probe": data["probe"],
            "surface": data["surface"],
        })
    if len(raw) != 10:
        raise RuntimeError(
            f"expected 10 {benchmark} cells, found {len(raw)}")
    union = np.unique(np.concatenate([cell["groups"] for cell in raw]))
    group_to_index = {group: i for i, group in enumerate(union)}
    cells = []
    for cell in raw:
        group_index = np.asarray(
            [group_to_index[group] for group in cell["groups"]])
        cells.append({
            "file": cell["file"],
            "probe_auc": float(roc_auc_score(cell["y"], cell["probe"])),
            "surface_auc": float(roc_auc_score(cell["y"], cell["surface"])),
            "probe": VectorWeightedAUC(
                cell["y"], cell["probe"], group_index),
            "surface": VectorWeightedAUC(
                cell["y"], cell["surface"], group_index),
        })
    return union, cells


def summarize(values):
    values = np.asarray(values)
    return {
        "bootstrap_mean": float(np.nanmean(values)),
        "ci95": [
            float(np.nanpercentile(values, 2.5)),
            float(np.nanpercentile(values, 97.5)),
        ],
        "p_gt_0": float(np.nanmean(values > 0)),
    }


def main():
    rng = np.random.default_rng(SEED)
    output = {"B": B, "seed": SEED, "estimand": (
        "unweighted mean checkpoint AUROC(Probe)-AUROC(Surface), with one "
        "shared cluster draw per benchmark and replicate"), "benchmarks": {}}
    benchmark_draws = {}
    for benchmark in BENCHMARKS:
        groups, cells = load_cells(benchmark)
        draws = []
        for start in range(0, B, CHUNK):
            size = min(CHUNK, B - start)
            counts = rng.multinomial(
                len(groups), np.full(len(groups), 1.0 / len(groups)), size=size)
            cell_deltas = [
                cell["probe"](counts) - cell["surface"](counts)
                for cell in cells
            ]
            draws.append(np.nanmean(np.column_stack(cell_deltas), axis=1))
        draws = np.concatenate(draws)
        benchmark_draws[benchmark] = draws
        point_deltas = np.asarray(
            [cell["probe_auc"] - cell["surface_auc"] for cell in cells])
        output["benchmarks"][benchmark] = {
            "n_cells": len(cells),
            "n_groups_union": len(groups),
            "point_mean": float(point_deltas.mean()),
            "point_median": float(np.median(point_deltas)),
            **summarize(draws),
        }

    pooled = np.mean(
        np.column_stack([benchmark_draws[b] for b in BENCHMARKS]), axis=1)
    output["pooled"] = {
        "n_cells": 30,
        "point_mean": float(np.mean([
            output["benchmarks"][b]["point_mean"] for b in BENCHMARKS])),
        **summarize(pooled),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
