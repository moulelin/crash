"""Cross-benchmark check for the code-masked constant (Appendix J).

For each (model, benchmark) cell we subtract a single constant 5-vector from
the emission logits before the argmax and score crash RE F1:

  in-benchmark   the fold-external column mean of the cell's own code-masked
                 prior (identical to cf_const in rq_center_ablation.py)
  cross-benchmark the column mean of the SAME model's code-masked prior on the
                 other benchmark (LCB <-> Codeforces), estimated with no data
                 from the evaluated cell at all

Prints both means over the 20 cells plus the per-cell table.  Read-only; writes
results/robustness/center_xbench.json.
"""

import json
import os

import numpy as np

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
OUT = "results/robustness/center_xbench.json"
LAB = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]
RE = LAB.index("runtime_error")
MODELS = ["Qwen_Qwen3-0.6B", "Qwen_Qwen3-1.7B", "Qwen_Qwen3-4B",
          "Qwen_Qwen3-8B", "Qwen_Qwen3-14B", "Qwen_Qwen3-32B",
          "meta-llama_Llama-3.2-1B-Instruct", "meta-llama_Llama-3.2-3B-Instruct",
          "meta-llama_Llama-3.1-8B-Instruct", "meta-llama_Llama-3.3-70B-Instruct"]
BENCH = ["lcb", "codeforces"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def group_folds(groups, k=5, seed=0):
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    g2f = {g: i % k for i, g in enumerate(ug)}
    return np.array([g2f[g] for g in groups])


def f1(y, pred):
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def cell(tag):
    say = np.load(f"{POSDIR}/{tag}.saylogits.f32.npy")[:, 0, :]
    meta = load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    pf = {r["problem_id"]: np.asarray(r["logits"], dtype=np.float32)
          for r in load_jsonl(f"{POSDIR}/{tag}.pofree.jsonl")}
    keep = [i for i, m in enumerate(meta)
            if not m.get("truncated") and (m.get("code_len") or 0) > 0
            and not np.isnan(say[i]).any()
            and m["problem_id"] in pf
            and not np.isnan(pf[m["problem_id"]]).any()]
    S = say[keep]
    M = [meta[i] for i in keep]
    y = np.asarray([m["true_label"] == "runtime_error" for m in M])
    groups = np.asarray([m["group"] for m in M])
    PFm = np.stack([pf[m["problem_id"]] for m in M])
    return S, y, groups, PFm


def main():
    store = {}
    for model in MODELS:
        for b in BENCH:
            tag = f"{model}__{model}__{b}"
            store[(model, b)] = cell(tag)

    rows = []
    for model in MODELS:
        for b in BENCH:
            S, y, groups, PFm = store[(model, b)]
            fold = group_folds(list(groups), 5)
            own = np.zeros(len(y), dtype=bool)
            for f in np.unique(fold):
                te = fold == f
                mu = PFm[~te].mean(0, keepdims=True)
                own[te] = (S[te] - mu).argmax(1) == RE
            other = BENCH[1 - BENCH.index(b)]
            mu_x = store[(model, other)][3].mean(0, keepdims=True)
            cross = (S - mu_x).argmax(1) == RE
            rows.append({"model": model, "benchmark": b,
                         "n": int(len(y)),
                         "in_benchmark_f1": f1(y, own),
                         "cross_benchmark_f1": f1(y, cross)})
            print(f"{model:34s} {b:11s} in={rows[-1]['in_benchmark_f1']:.3f} "
                  f"cross={rows[-1]['cross_benchmark_f1']:.3f}")

    mi = float(np.mean([r["in_benchmark_f1"] for r in rows]))
    mx = float(np.mean([r["cross_benchmark_f1"] for r in rows]))
    up = sum(1 for r in rows if r["cross_benchmark_f1"] > r["in_benchmark_f1"])
    print(f"\nmean in-benchmark  {mi:.4f}")
    print(f"mean cross-benchmark {mx:.4f}")
    print(f"cross above in-benchmark in {up}/{len(rows)} cells")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"cells": rows, "mean_in_benchmark": mi,
               "mean_cross_benchmark": mx, "cross_above_in": up},
              open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
