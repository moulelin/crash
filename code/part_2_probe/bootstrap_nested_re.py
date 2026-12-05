"""Problem-cluster bootstrap CIs for nested RE-vs-rest probe metrics."""

import argparse
import glob
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = os.path.dirname(__file__)
NESTED = os.path.join(HERE, "results", "nested")


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def bootstrap(path, draws, seed):
    rows = load_jsonl(path)
    groups = {}
    for r in rows:
        gid = r.get("group") or r.get("problem_id")
        groups.setdefault(gid, []).append(r)
    gids = sorted(groups)
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(draws):
        sampled = rng.choice(gids, size=len(gids), replace=True)
        rr = [r for gid in sampled for r in groups[gid]]
        y = np.fromiter((r["true_label"] == "runtime_error" for r in rr), int)
        if y.min() == y.max():
            continue
        p = np.fromiter((r["probabilities"].get("runtime_error", 0.0)
                         for r in rr), float)
        aucs.append(roc_auc_score(y, p))
        aps.append(average_precision_score(y, p))
    y0 = np.fromiter((r["true_label"] == "runtime_error" for r in rows), int)
    p0 = np.fromiter((r["probabilities"].get("runtime_error", 0.0)
                      for r in rows), float)
    q = lambda xs: [float(v) for v in np.quantile(xs, [0.025, 0.975])]
    return {
        "file": os.path.basename(path),
        "n": len(rows),
        "n_groups": len(gids),
        "prevalence": float(y0.mean()),
        "roc_auc": float(roc_auc_score(y0, p0)),
        "roc_auc_ci95": q(aucs),
        "average_precision": float(average_precision_score(y0, p0)),
        "average_precision_ci95": q(aps),
        "bootstrap_draws": len(aucs),
        "seed": seed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", help="nested_oof JSONL files")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=os.path.join(NESTED, "nested_re_ci.json"))
    a = p.parse_args()
    paths = a.paths or sorted(glob.glob(os.path.join(NESTED, "*.nested_oof.jsonl")))
    results = [bootstrap(path, a.draws, a.seed + i) for i, path in enumerate(paths)]
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as out:
        json.dump({"cells": results}, out, indent=2)
    print(f"wrote {len(results)} cells -> {a.output}")


if __name__ == "__main__":
    main()
