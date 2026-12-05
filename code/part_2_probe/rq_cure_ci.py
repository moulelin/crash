"""Bootstrap intervals for the data-side cure.

results/cure holds a positive intervention: a LoRA
fit on a few hundred cross-author crash diagnoses restores runtime_error
reporting.  Its held-out split is small (about 190 items), so the point
estimates need problem-clustered intervals before they can carry a claim.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def rates(rows):
    y = np.asarray([r["true"] == "runtime_error" for r in rows])
    p = np.asarray([r["pred"] == "runtime_error" for r in rows])
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    tn = int((~y & ~p).sum())
    return {"re_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "false_alarm": fp / (fp + tn) if fp + tn else 0.0}


def boot(rows, key, n_boot, rng):
    by_g = defaultdict(list)
    for r in rows:
        by_g[r.get("problem_id") or r.get("group") or id(r)].append(r)
    gs = list(by_g)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(gs), size=len(gs), replace=True)
        sub = [r for i in pick for r in by_g[gs[i]]]
        vals.append(rates(sub)[key])
    v = np.asarray(vals)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/cure")
    p.add_argument("--out", default="results/robustness/cure_ci.json")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    files = sorted(f for f in glob.glob(os.path.join(a.dir, "*.json"))
                   if "cure_summary" not in f)
    summary = json.load(open(glob.glob(os.path.join(
        a.dir, "*cure_summary.json"))[0]))

    per_sample = {}
    for f in files:
        d = json.load(open(f))
        per_sample[(d["condition"], d["data"])] = d["per_sample"]
    for d in summary["results"]:
        per_sample.setdefault((d["condition"], d["data"]), d.get("per_sample"))

    out = []
    print(f"{'condition':<16}{'data':<12}{'n':>5}{'RE F1':>8}"
          f"{'95% CI':>18}{'prec':>7}{'rec':>7}{'FA':>7}")
    for (cond, data), rows in sorted(per_sample.items()):
        if not rows:
            continue
        r = rates(rows)
        ci = boot(rows, "re_f1", a.n_boot, rng)
        out.append({"condition": cond, "data": data, "n": len(rows),
                    **r, "re_f1_ci95": ci})
        print(f"{cond:<16}{data:<12}{len(rows):5d}{r['re_f1']:8.3f}"
              f"  [{ci[0]:.3f},{ci[1]:.3f}]{r['precision']:7.3f}"
              f"{r['recall']:7.3f}{r['false_alarm']:7.3f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
