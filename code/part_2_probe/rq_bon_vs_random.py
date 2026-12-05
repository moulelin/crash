"""Best-of-n against random and verbal-confidence baselines.

tab_bestofn reports Delta = Probe - Verbal, but verbal confidence is below
random selection in several cells, so beating it is not evidence that the probe
selects well.  This script re-reads the stored per-problem outcomes and adds

  probe_minus_random    the only comparison that shows selection value at all
  probe_minus_logprob   already present, recomputed for a like-for-like table
  verbal_minus_random   quantifies how much worse than chance verbal ranking is

It also replaces the independent-cell pooling with a benchmark-shared cluster
bootstrap.  All models in a benchmark are scored on the same tasks, and
Codeforces problems from the same contest share a split group.  The robust
variant therefore draws one set of problem clusters for LiveCodeBench and one
set of contest clusters for Codeforces, applying each draw to every model in
that benchmark.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np


HERE = os.path.dirname(__file__)


def load_problem_groups(cell):
    """Recover the original split group for every retained problem."""
    path = cell["record_path"]
    if not os.path.isabs(path):
        path = os.path.join(HERE, path)
    groups = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            problem = row["problem_id"]
            group = row.get("group") or problem
            previous = groups.setdefault(problem, group)
            if previous != group:
                raise ValueError(f"inconsistent group for {problem}: "
                                 f"{previous} versus {group}")
    return groups


def attach_clusters(cells):
    for cell in cells:
        groups = load_problem_groups(cell)
        for row in cell["problem_rows"]:
            row["cluster_id"] = groups[row["problem_id"]]


def grouped_differences(cell, a, b):
    grouped = defaultdict(list)
    for row in cell["problem_rows"]:
        grouped[row["cluster_id"]].append(
            row["outcomes"][a] - row["outcomes"][b])
    return {group: np.asarray(values, dtype=float)
            for group, values in grouped.items()}


def mean_for_draw(grouped, draw):
    pieces = [grouped[group] for group in draw if group in grouped]
    if not pieces:
        return np.nan
    return float(np.concatenate(pieces).mean())


def paired_interval(cell, a, b, n_boot, rng):
    grouped = grouped_differences(cell, a, b)
    clusters = np.asarray(sorted(grouped), dtype=object)
    point = mean_for_draw(grouped, clusters)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        draw = clusters[rng.integers(0, len(clusters), size=len(clusters))]
        boot[i] = mean_for_draw(grouped, draw)
    return {"delta": point,
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "n_clusters": len(clusters)}


def pooled_independent(cells, a, b, n_boot, rng):
    """Cluster-resample every cell independently (comparison only)."""
    grouped = [grouped_differences(cell, a, b) for cell in cells]
    clusters = [np.asarray(sorted(item), dtype=object) for item in grouped]
    means = np.asarray([
        mean_for_draw(item, names) for item, names in zip(grouped, clusters)])
    boot = np.empty(n_boot)
    for i in range(n_boot):
        values = []
        for item, names in zip(grouped, clusters):
            draw = names[rng.integers(0, len(names), size=len(names))]
            values.append(mean_for_draw(item, draw))
        boot[i] = np.mean(values)
    return {"delta": float(means.mean()),
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "wins": int((means > 1e-12).sum()),
            "ties": int((np.abs(means) <= 1e-12).sum()),
            "losses": int((means < -1e-12).sum())}


def pooled_clustered(cells, a, b, n_boot, rng):
    """One cluster draw per benchmark, shared by every model scored on it."""
    by_bench = defaultdict(list)
    for c in cells:
        by_bench[c["benchmark"]].append(c)

    packed = {}
    for bench, cs in by_bench.items():
        universe = np.asarray(sorted({
            row["cluster_id"] for cell in cs for row in cell["problem_rows"]
        }), dtype=object)
        packed[bench] = {
            "clusters": universe,
            "cells": [grouped_differences(cell, a, b) for cell in cs],
        }

    def stat(draws):
        vals = []
        for bench, item in packed.items():
            for cell in item["cells"]:
                value = mean_for_draw(cell, draws[bench])
                if np.isfinite(value):
                    vals.append(value)
        return float(np.mean(vals))

    point = stat({bench: item["clusters"]
                  for bench, item in packed.items()})
    boot = np.empty(n_boot)
    for i in range(n_boot):
        draws = {}
        for bench, item in packed.items():
            clusters = item["clusters"]
            draws[bench] = clusters[
                rng.integers(0, len(clusters), size=len(clusters))]
        boot[i] = stat(draws)
    return {"delta": point,
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "cluster_unit": {
                "lcb": "problem",
                "codeforces": "contest",
            }}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default="results/bon/bestofn_fixed_t1layer.json")
    p.add_argument("--out", default="results/robustness/bon_vs_random.json")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    src = json.load(open(a.json))
    cells = src["cells"]
    attach_clusters(cells)
    rng = np.random.default_rng(a.seed)

    pairs = [("probe", "random"), ("probe", "verbal"), ("probe", "logprob"),
             ("verbal", "random"), ("logprob", "random")]

    out = {
        "source": a.json,
        "n_cells": len(cells),
        "bootstrap": {
            "draws": a.n_boot,
            "seed": a.seed,
            "cell_units": {"lcb": "problem", "codeforces": "contest"},
            "pooled_dependence": "one shared cluster draw per benchmark",
        },
        "cells": [],
        "pooled": {},
    }
    for c in cells:
        row = {"model": c["model"], "benchmark": c["benchmark"],
               "n_problems": c["n_problems"],
               "pass_at_1": c["pass_at_1"], "comparisons": {}}
        for x, y in pairs:
            row["comparisons"][f"{x}_minus_{y}"] = paired_interval(
                c, x, y, a.n_boot, rng)
        out["cells"].append(row)

    for x, y in pairs:
        k = f"{x}_minus_{y}"
        out["pooled"][k] = {
            "independent": pooled_independent(cells, x, y, a.n_boot, rng),
            "benchmark_clustered": pooled_clustered(cells, x, y, a.n_boot, rng),
        }

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)

    print(f"{'cell':<34}{'Rand':>7}{'Verb':>7}{'LP':>7}{'Probe':>7}"
          f"{'P-Rand':>9}{'95% CI':>18}")
    for r in out["cells"]:
        p1 = r["pass_at_1"]
        d = r["comparisons"]["probe_minus_random"]
        name = f"{r['model'].split('/')[-1]}/{r['benchmark']}"
        print(f"{name:<34}{100*p1['random']:7.1f}{100*p1['verbal']:7.1f}"
              f"{100*p1['logprob']:7.1f}{100*p1['probe']:7.1f}"
              f"{100*d['delta']:+9.2f}"
              f"  [{100*d['ci95'][0]:+.2f},{100*d['ci95'][1]:+.2f}]")
    print("\npooled (points x100)")
    for k, v in out["pooled"].items():
        ind, cl = v["independent"], v["benchmark_clustered"]
        print(f"  {k:<24} indep {100*ind['delta']:+.2f} "
              f"[{100*ind['ci95'][0]:+.2f},{100*ind['ci95'][1]:+.2f}] "
              f"W/T/L={ind['wins']}/{ind['ties']}/{ind['losses']}   "
              f"clustered {100*cl['delta']:+.2f} "
              f"[{100*cl['ci95'][0]:+.2f},{100*cl['ci95'][1]:+.2f}]")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
