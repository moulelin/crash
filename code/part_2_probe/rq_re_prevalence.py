"""
Is low verbal RE F1 just a base-rate effect?

From every cell's verbal confusion matrix (records/*.metrics.json) take, for each outcome class c,
the verbal one-vs-rest F1 and the class prevalence. Two analyses:
  (1) RE only: verbal RE F1 regressed on RE prevalence across cells.
  (2) class x cell panel: F1_c = a + b * prevalence_c + g * [c == RE] (+ cell fixed effects).
      g < 0 with a CI excluding zero means RE is reported worse than a class of the same prevalence.
CIs come from a bootstrap that resamples whole cells (all classes of a cell move together).

Usage:
  python rq_re_prevalence.py --metrics-dir results/records
"""
import os
import glob
import json
import argparse

import numpy as np

CLASSES = ["passed", "runtime_error", "wrong_answer", "timeout"]  # compile_error is ~0% everywhere


def cell_stats(path):
    m = json.load(open(path))
    conf, n = m["confusion"], m["n"]
    out = {}
    for c in CLASSES:
        support = m["true_dist"].get(c, 0)
        tp = conf.get(c, {}).get(c, 0)
        pred = sum(row.get(c, 0) for row in conf.values())
        f1 = 2 * tp / (support + pred) if support + pred else np.nan
        out[c] = {"f1": f1, "prev": support / n, "support": support, "pred": pred}
    return out


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def design(rows, cells, fe):
    """rows: (cell_idx, class, prev, f1). Returns X, y and the column names."""
    names = ["intercept", "prevalence", "is_RE"]
    X = [[1.0, r[2], float(r[1] == "runtime_error")] for r in rows]
    if fe:
        for k in range(1, len(cells)):
            names.append(f"cell[{cells[k]}]")
        X = [x + [float(r[0] == k) for k in range(1, len(cells))] for x, r in zip(X, rows)]
    return np.asarray(X), np.asarray([r[3] for r in rows]), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", default=os.path.join(os.path.dirname(__file__), "results", "records"))
    ap.add_argument("--include", default=None, help="regex on the cell name, e.g. '^(Qwen|meta-llama)' for the 30-cell grid")
    ap.add_argument("--min-support", type=int, default=10, help="drop class-cells with fewer true samples")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "rq_re_prevalence.json"))
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.metrics_dir, "*.metrics.json")))
    if a.include:
        import re
        paths = [p for p in paths if re.search(a.include, os.path.basename(p))]
    cells = [os.path.basename(p).replace(".metrics.json", "") for p in paths]
    stats = [cell_stats(p) for p in paths]
    rows = [(i, c, s[c]["prev"], s[c]["f1"]) for i, s in enumerate(stats) for c in CLASSES
            if s[c]["support"] >= a.min_support and not np.isnan(s[c]["f1"])]
    print(f"{len(cells)} cells, {len(rows)} class-cells (support >= {a.min_support})")

    rng = np.random.default_rng(a.seed)
    re_rows = [r for r in rows if r[1] == "runtime_error"]

    def fit_all(sel_cells):
        rs = [r for k in sel_cells for r in rows if r[0] == k]
        rr = [r for r in rs if r[1] == "runtime_error"]
        out = {}
        Xr = np.asarray([[1.0, r[2]] for r in rr])
        out["re_only_slope"] = ols(Xr, np.asarray([r[3] for r in rr]))[1]
        # residual gap at the mean RE prevalence vs. other classes' fitted F1 at that prevalence
        for fe in (False, True):
            remap = {k: j for j, k in enumerate(sorted(set(r[0] for r in rs)))}
            rs2 = [(remap[r[0]],) + r[1:] for r in rs]
            X, y, names = design(rs2, sorted(remap.values()), fe)
            b = ols(X, y)
            out[f"is_RE{'_fe' if fe else ''}"] = b[2]
            out[f"prevalence{'_fe' if fe else ''}"] = b[1]
        return out

    point = fit_all(range(len(cells)))
    boots = {k: [] for k in point}
    for _ in range(a.n_boot):
        sel = rng.choice(len(cells), size=len(cells))
        try:
            for k, v in fit_all(sel).items():
                boots[k].append(v)
        except (np.linalg.LinAlgError, IndexError):
            continue
    res = {k: {"est": float(point[k]), "ci": [float(np.percentile(boots[k], 2.5)),
                                              float(np.percentile(boots[k], 97.5))]} for k in point}

    re_prev = np.array([r[2] for r in re_rows]); re_f1 = np.array([r[3] for r in re_rows])
    oth = [r for r in rows if r[1] != "runtime_error"]
    # other classes in the RE prevalence range: how well are they reported?
    lo, hi = re_prev.min(), re_prev.max()
    matched = [r[3] for r in oth if lo <= r[2] <= hi]
    res["summary"] = {
        "n_cells": len(cells), "n_class_cells": len(rows),
        "re_prevalence_range": [float(lo), float(hi)], "re_prevalence_mean": float(re_prev.mean()),
        "re_f1_mean": float(re_f1.mean()), "re_f1_max": float(re_f1.max()),
        "other_classes_in_re_prev_range": {"n": len(matched), "f1_mean": float(np.mean(matched)) if matched else None},
        "per_class_mean_f1": {c: float(np.mean([r[3] for r in rows if r[1] == c])) for c in CLASSES},
        "per_class_mean_prev": {c: float(np.mean([r[2] for r in rows if r[1] == c])) for c in CLASSES},
    }
    res["cells"] = {cell: {c: s[c] for c in CLASSES} for cell, s in zip(cells, stats)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)

    s = res["summary"]
    print(f"RE prevalence {s['re_prevalence_range'][0]:.2f}-{s['re_prevalence_range'][1]:.2f} "
          f"(mean {s['re_prevalence_mean']:.2f}); RE verbal F1 mean {s['re_f1_mean']:.3f}, max {s['re_f1_max']:.3f}")
    print(f"other classes with prevalence in that range: n={s['other_classes_in_re_prev_range']['n']}, "
          f"mean verbal F1 {s['other_classes_in_re_prev_range']['f1_mean']:.3f}")
    print("per-class mean F1 / prevalence: " + ", ".join(
        f"{c} {s['per_class_mean_f1'][c]:.3f}/{s['per_class_mean_prev'][c]:.2f}" for c in CLASSES))
    for k in ["re_only_slope", "prevalence", "is_RE", "prevalence_fe", "is_RE_fe"]:
        print(f"  {k:16} {res[k]['est']:+.3f}  [{res[k]['ci'][0]:+.3f}, {res[k]['ci'][1]:+.3f}]")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
