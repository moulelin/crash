"""Test whether the code-masked prior does anything a constant cannot.

tab_position reports +ctr (a fold-external constant logit mean) beside +CF (the
per-problem code-masked prior), but the paper only discusses +CF.  If the
per-problem term carries no information, the reported "unlock" is a threshold
move and must be described as one.  This script decomposes the intervention on
the stored emission logits, adding two controls the original run did not have.

Variants, all applied to the same five label first-token logits S
  raw        argmax S
  ctr        argmax (S - mean of training-fold S)          fold-external constant
  cf         argmax (S - per-problem code-masked prior)    the paper's Eq. 2
  cf_const   argmax (S - column mean of the code-masked prior)
             keeps the magnitude of the code-masked offset, deletes every bit of
             per-problem variation; the difference cf - cf_const isolates
             whatever the "code-masked" part actually contributes
  prev       argmax (S + b*e_RE), b set on training folds so that the predicted
             crash count matches the training crash prevalence
             uses one scalar, the base rate, and no representation at all

Reports F1 / precision / recall / false-alarm rate per variant, plus paired
problem-cluster bootstrap intervals on the F1 differences that matter.
"""

import argparse
import glob
import json
import os

import numpy as np

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
LAB = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]
RE = LAB.index("runtime_error")


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def group_folds(groups, k=5, seed=0):
    """Identical to extract_pofree.group_folds so folds match the stored run."""
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    g2f = {g: i % k for i, g in enumerate(ug)}
    return np.array([g2f[g] for g in groups])


def counts(y, pred):
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"f1": f1,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "false_alarm": fp / (fp + tn) if fp + tn else 0.0,
            "n_pred_re": tp + fp}


def prevalence_bias(S, y, fold):
    """Fold-external scalar added to the RE logit to hit the training base rate."""
    pred = np.zeros(len(y), dtype=bool)
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        target = y[tr].mean()
        lo, hi = -200.0, 200.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Z = S[tr].copy()
            Z[:, RE] += mid
            rate = (Z.argmax(1) == RE).mean()
            if rate < target:
                lo = mid
            else:
                hi = mid
        b = 0.5 * (lo + hi)
        Z = S[te].copy()
        Z[:, RE] += b
        pred[te] = Z.argmax(1) == RE
    return pred


def variants(S, y, groups, folds, PFm):
    fold = group_folds(list(groups), folds)
    out = {"raw": S.argmax(1) == RE}

    ctr = np.zeros(len(y), dtype=bool)
    for f in np.unique(fold):
        te = fold == f
        mu = S[~te].mean(0, keepdims=True)
        ctr[te] = (S[te] - mu).argmax(1) == RE
    out["ctr"] = ctr

    out["cf"] = (S - PFm).argmax(1) == RE

    cf_const = np.zeros(len(y), dtype=bool)
    for f in np.unique(fold):
        te = fold == f
        mu = PFm[~te].mean(0, keepdims=True)
        cf_const[te] = (S[te] - mu).argmax(1) == RE
    out["cf_const"] = cf_const

    out["prev"] = prevalence_bias(S, y, fold)
    return out


def paired_boot(y, pa, pb, groups, n_boot, rng):
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    d = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_by_g[g] for g in pick])
        d.append(counts(y[sel], pa[sel])["f1"] - counts(y[sel], pb[sel])["f1"])
    d = np.asarray(d)
    return {"mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)), "p_gt_0": float((d > 0).mean())}


def run(tag, a, rng):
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

    preds = variants(S, y, groups, a.folds, PFm)
    out = {"tag": tag, "n": int(len(y)), "prevalence": float(y.mean()),
           "offset_const": [float(v) for v in PFm.mean(0)],
           "offset_problem_sd": [float(v) for v in PFm.std(0)],
           "variants": {k: counts(y, v) for k, v in preds.items()},
           "paired": {}}
    for a_, b_ in [("cf", "ctr"), ("cf", "cf_const"), ("cf", "prev"),
                   ("ctr", "prev"), ("cf", "raw")]:
        out["paired"][f"{a_}-{b_}"] = paired_boot(
            y, preds[a_], preds[b_], groups, a.n_boot, rng)

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"{tag}.center.json"), "w"),
              indent=2)
    v = out["variants"]
    print(f"DONE {tag} (n={len(y)}, prev={y.mean():.3f})  "
          + "  ".join(f"{k}={v[k]['f1']:.3f}" for k in
                      ["raw", "ctr", "cf", "cf_const", "prev"]), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="*", default=None)
    p.add_argument("--out-dir", default="results/robustness/center")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tags = a.tags or sorted(
        os.path.basename(p_)[: -len(".pofree.jsonl")]
        for p_ in glob.glob(f"{POSDIR}/*.pofree.jsonl"))
    rng = np.random.default_rng(a.seed)
    for t in tags:
        try:
            run(t, a, rng)
        except Exception as e:
            print(f"FAIL {t}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
