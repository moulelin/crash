"""
RQ4 best-of-n, strengthened version, showing the hard cash value of self-assessment.

Setting: generate k candidates per problem, score each with a signal that costs zero executions,
deliver only the highest-scoring one, and check whether it actually passes. The signals compared are
  random / avg_logprob / verbal_confidence / probe (ours) / oracle (execution upper bound)

Key corrections over rq4_apply.py, which decide whether this number can go in the paper:
  1. decidable subset: compare pass@1 only on problems with at least one passing and one failing candidate.
     Over the full set 80 to 95% of problems are all-fail, where any choice scores 0, which floods every
     strategy down to the base rate and washes out the probe advantage. Selection is only meaningful on decidable problems.
  2. exact random tie-breaking: verbal_confidence is an integer in 0-100, so ties are frequent and
     np.argmax always takes the lowest index, which is pseudo-deterministic and unfair. Here we take the
     expectation of the outcome over the argmax positions, which is exactly the random tie-break expectation
     and needs no Monte Carlo. Under this framing random automatically equals the candidate pass rate, so all five strategies share one convention.
  3. paired bootstrap 95% CI, resampling problems, reporting the significance of the probe-verbal and
     probe-logprob differences rather than point estimates alone.
  4. crash attribution: on decidable problems, the expected fraction of selected candidates that crash (CE/RE/TLE).
     Verbal rarely reports crashes, so it selects the crashing candidate more often, while the probe avoids it,
     which connects the best-of-n win back to the core finding of the paper.

Inputs depend only on existing artifacts (CPU, no GPU and no regeneration):
  - the records from gen_diag.py (code, true_label, predicted_label,
    confidence / avg_logprob / truncated / problem_id)
  - the T2 OOF p_pass from train_probes.py (out-of-fold, no leakage)

Usage:
  # a single (model, benchmark) cell
  python bon_select.py \
      --oof results/probes/Qwen_Qwen3-8B__Qwen_Qwen3-8B__bigcodebench.last.oof.jsonl \
      --records results/records/Qwen_Qwen3-8B__bigcodebench.records.jsonl

  # after all cells are done, pool across cells for the overall table and CI
  python bon_select.py --aggregate "results/rq4/*.bon.json"
"""
import os
import sys
import json
import glob
import argparse
from collections import defaultdict

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "rq4")
CRASH = {"compile_error", "runtime_error", "timeout"}
STRATS = ["random", "avg_logprob", "verbal_confidence", "probe", "combo", "oracle"]
# oracle is not a deployable strategy, it is the execution upper bound; significance is tested between deployable signals only.
DEPLOYABLE = ["random", "avg_logprob", "verbal_confidence", "probe", "combo"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def verbal_p_pass(r):
    """Fold the verbal (predicted_label, confidence) pair into one p_pass proxy score (signal A).
    Saying 'passed' gives conf/100, saying anything else gives 1 - conf/100. A missing confidence is treated as 50."""
    c = r["confidence"]
    c = 50 if c is None or c < 0 else min(max(c, 0), 100)
    return c / 100.0 if r["predicted_label"] == "passed" else 1.0 - c / 100.0


def strat_scores(samples):
    """Score each strategy assigns to the k candidates of this problem (larger means delivered first)."""
    k = len(samples)
    return {
        "random": np.zeros(k),                       # all tied -> tie-break is random
        "avg_logprob": np.array([s["avg_logprob"] if s["avg_logprob"] is not None
                                 else -np.inf for s in samples]),
        "verbal_confidence": np.array([verbal_p_pass(s) for s in samples]),
        "probe": np.array([s["p_pass"] for s in samples]),
        "combo": np.array([s.get("combo_score", s["p_pass"]) for s in samples]),
    }


# ---------- combined probe + logprob signal (2-feature LR without sklearn, OOF) ----------
def _logreg_fit(X, y, l2=1.0, iters=50):
    """Newton-IRLS logistic regression (with bias; standardisation is done by the caller). X is [n,d], y in {0,1}."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    R = l2 * np.eye(d + 1)
    R[-1, -1] = 0.0  # do not regularise the bias
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + R @ w
        S = p * (1 - p)
        H = Xb.T @ (Xb * S[:, None]) + R
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return w


def _logreg_score(w, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return 1.0 / (1.0 + np.exp(-Xb @ w))


def combo_oof(recs, n_folds=5):
    """Compute the OOF combo p(pass) = LR([z(probe_p_pass), z(avg_logprob)]) for every sample.
    Grouped by GroupKFold (no leakage); a missing logprob is imputed with the column mean. The result is written back to r['combo_score']."""
    pp = np.array([r["p_pass"] for r in recs], dtype=float)
    lp = np.array([r["avg_logprob"] if r["avg_logprob"] is not None else np.nan
                   for r in recs], dtype=float)
    lp[np.isnan(lp)] = np.nanmean(lp) if np.isfinite(np.nanmean(lp)) else 0.0
    y = np.array([1.0 if r["true_label"] == "passed" else 0.0 for r in recs])
    groups = np.array([r["group"] for r in recs])
    uniq = sorted(set(groups))
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    gf = np.array([fold_of[g] for g in groups])
    F = np.vstack([pp, lp]).T
    out = np.zeros(len(recs))
    for f in range(n_folds):
        tr, te = gf != f, gf == f
        if tr.sum() == 0 or te.sum() == 0:
            continue
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        if len(set(y[tr])) < 2:           # this fold's training set has one class only, so fall back to the probe score
            out[te] = pp[te]
            continue
        w = _logreg_fit((F[tr] - mu) / sd, y[tr])
        out[te] = _logreg_score(w, (F[te] - mu) / sd)
    for r, c in zip(recs, out):
        r["combo_score"] = float(c)


def expected_over_tiebreak(values, scores):
    """Expected values of the candidate that argmax selects under random tie-breaking.
    This is the mean of values over the positions attaining the maximum score (uniform random among ties). Exact, no sampling."""
    m = scores.max()
    win = scores >= m - 1e-12
    return float(values[win].mean())


def per_problem_outcomes(by_prob):
    """Per problem, compute E[pass] and E[selected candidate crashes] for each strategy. Returns one row per problem."""
    rows = []
    for pid, ss in by_prob.items():
        if len(ss) < 2:
            continue
        passed = np.array([s["true_label"] == "passed" for s in ss], dtype=float)
        crash = np.array([s["true_label"] in CRASH for s in ss], dtype=float)
        npass = int(passed.sum())
        cls = ("all_pass" if npass == len(ss) else
               "all_fail" if npass == 0 else "decidable")
        sc = strat_scores(ss)
        e_pass = {"oracle": 1.0 if npass > 0 else 0.0}
        e_crash = {"oracle": 0.0 if npass > 0 else float(crash.mean())}
        for st, s in sc.items():
            e_pass[st] = expected_over_tiebreak(passed, s)
            e_crash[st] = expected_over_tiebreak(crash, s)
        rows.append({"problem_id": pid, "k": len(ss), "n_pass": npass,
                     "class": cls, "e_pass": e_pass, "e_crash": e_crash})
    return rows


def pass_at_1(rows, strat):
    return float(np.mean([r["e_pass"][strat] for r in rows])) if rows else None


def crash_rate(rows, strat):
    return float(np.mean([r["e_crash"][strat] for r in rows])) if rows else None


def paired_ci(rows, a, b, field="e_pass", B=2000, seed=0):
    """Paired bootstrap over problems, reporting the mean and 95% CI of the (a-b) difference."""
    if not rows:
        return None
    d = np.array([r[field][a] - r[field][b] for r in rows])
    rng = np.random.RandomState(seed)
    n = len(d)
    boot = np.array([d[rng.randint(0, n, n)].mean() for _ in range(B)])
    return {"delta": float(d.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_gt0": float((boot > 0).mean())}


def headroom(rows):
    """Normalised fraction of the headroom captured, (strat-random)/(oracle-random), over the full set.
    Only this quantity is comparable across models when base and oracle rates differ widely."""
    rnd = pass_at_1(rows, "random")
    orc = pass_at_1(rows, "oracle")
    denom = (orc - rnd) if orc is not None and rnd is not None else None
    if not denom:
        return {}
    return {st: (pass_at_1(rows, st) - rnd) / denom for st in STRATS}


def summarize(rows, label):
    dec = [r for r in rows if r["class"] == "decidable"]
    out = {
        "label": label,
        "n_problems": len(rows),
        "class_dist": {c: sum(1 for r in rows if r["class"] == c)
                       for c in ("all_fail", "decidable", "all_pass")},
        "pass@1_full": {st: pass_at_1(rows, st) for st in STRATS},
        "pass@1_decidable": {st: pass_at_1(dec, st) for st in STRATS},
        "headroom_full": headroom(rows),
        "n_decidable": len(dec),
        "decidable_crash_rate": {st: crash_rate(dec, st) for st in STRATS},
        "sig_decidable": {
            "probe_vs_verbal": paired_ci(dec, "probe", "verbal_confidence"),
            "probe_vs_logprob": paired_ci(dec, "probe", "avg_logprob"),
            "probe_vs_random": paired_ci(dec, "probe", "random"),
            "combo_vs_logprob": paired_ci(dec, "combo", "avg_logprob"),
            "combo_vs_probe": paired_ci(dec, "combo", "probe"),
        },
    }
    return out, dec


def print_table(s):
    print(f"\n== {s['label']} ==  problems {s['n_problems']} "
          f"(all_fail {s['class_dist']['all_fail']} / "
          f"decidable {s['class_dist']['decidable']} / "
          f"all_pass {s['class_dist']['all_pass']})")
    print(f"  {'strategy':18}{'pass@1_full':>13}{'pass@1_decid':>14}"
          f"{'decid_crash':>13}")
    for st in STRATS:
        f = s["pass@1_full"][st]
        d = s["pass@1_decidable"][st]
        c = s["decidable_crash_rate"][st]
        fs = f"{f:.3f}" if f is not None else "  NA"
        ds = f"{d:.3f}" if d is not None else "  NA"
        cs = f"{c:.3f}" if c is not None else "  NA"
        print(f"  {st:18}{fs:>13}{ds:>14}{cs:>13}")
    sg = s["sig_decidable"]
    for k, v in sg.items():
        if v:
            print(f"  delta {k:20} {v['delta']:+.3f}  "
                  f"95%CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]  "
                  f"P(>0)={v['p_gt0']:.2f}")


def run_cell(a):
    os.makedirs(a.out_dir, exist_ok=True)
    oof = {r["sample_id"]: r["p_pass"] for r in load_jsonl(a.oof)}
    recs = [r for r in load_jsonl(a.records)
            if r["sample_id"] in oof and not r.get("truncated") and r["code"].strip()]
    for r in recs:
        r["p_pass"] = oof[r["sample_id"]]
    combo_oof(recs)
    by_prob = defaultdict(list)
    for r in recs:
        by_prob[r["problem_id"]].append(r)
    rows = per_problem_outcomes(by_prob)

    tag = os.path.basename(a.oof).replace(".oof.jsonl", "")
    summ, dec = summarize(rows, tag)
    # store the per-problem expectations of decidable problems, for cross-cell pooling via --aggregate
    summ["decidable_rows"] = [{"problem_id": r["problem_id"], "class": r["class"],
                               "e_pass": r["e_pass"], "e_crash": r["e_crash"]}
                              for r in dec]
    out = os.path.join(a.out_dir, f"{tag}.bon.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)
    print_table(summ)
    print(f"\nresults -> {out}")


def run_aggregate(a):
    """Pool decidable problems across all cells for the overall table and CI (the headline number of the paper)."""
    files = sorted(glob.glob(a.aggregate))
    pooled = []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        for r in d.get("decidable_rows", []):
            pooled.append(r)
    print(f"pooled {len(files)} cells, {len(pooled)} decidable problems in total")
    if not pooled:
        print("no decidable problems; run a single cell first to produce .bon.json")
        return
    # reuse the summarize convention (everything here is decidable, so full == decidable)
    summ, _ = summarize(pooled, f"POOLED ({len(files)} cells)")
    print_table(summ)
    out = os.path.join(a.out_dir, "POOLED.bon.json")
    summ.pop("decidable_rows", None)
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(summ, fp, ensure_ascii=False, indent=2)
    print(f"\noverall table -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oof", help="the .oof.jsonl from train_probes T2")
    p.add_argument("--records", help="the .records.jsonl from gen_diag")
    p.add_argument("--aggregate", help='pool across cells, e.g. "results/rq4/*.bon.json"')
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    if a.aggregate:
        run_aggregate(a)
    elif a.oof and a.records:
        run_cell(a)
    else:
        p.error("pass --oof and --records for a single cell, or --aggregate to pool")


if __name__ == "__main__":
    main()
