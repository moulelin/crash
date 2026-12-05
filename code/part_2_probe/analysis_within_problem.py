"""
Phase-2 priority 1: the within-problem control, deciding whether the projection-loss-diverges-with-scale claim survives.

This is the gold control for the difficulty confound. The k candidates of one problem have constant difficulty, so the AUC
separating crash from non-crash within a problem carries no problem-difficulty information. At the problem_end position the
within-problem AUC should land exactly on 0.5 (same problem, same prefix, identical features, all ties), which is a built-in sanity check.

For each (model, dataset) and each anatomical position:
  pooled AUC   the existing result (difficulty mixed in)
  within AUC   the within-problem AUC (difficulty removed), where the probe uses the GroupKFold OOF probabilities of that position's best layer
  say within   the within-problem AUC of the label logits P(re) at the emission position (no training)

Also included: the IDK risk-coverage curve (whether the question_end probe supports selective answering, a prerequisite for gating at generation time).

Usage (inside the GPU container): python3 analysis_within_problem.py
"""
import os
import sys
import json
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_probes as TP  # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
IDKDIR = os.path.expandvars("${SCRATCH_ROOT}/idk")
PROBE_DIR = os.path.join(os.path.dirname(__file__), "results", "positions")
OUT = os.path.join(PROBE_DIR, "within_problem.json")
LAB = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]
RE = LAB.index("runtime_error")

TAGS = [
    "Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__lcb",
    "Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__codeforces",
    "Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb",
    "Qwen_Qwen3-8B__Qwen_Qwen3-8B__codeforces",
    "Qwen_Qwen3-14B__Qwen_Qwen3-14B__lcb",
    "Qwen_Qwen3-14B__Qwen_Qwen3-14B__codeforces",
    "Qwen_Qwen3-32B__Qwen_Qwen3-32B__lcb",
    "Qwen_Qwen3-32B__Qwen_Qwen3-32B__codeforces",
    "meta-llama_Llama-3.1-8B-Instruct__meta-llama_Llama-3.1-8B-Instruct__lcb",
    "meta-llama_Llama-3.1-8B-Instruct__meta-llama_Llama-3.1-8B-Instruct__codeforces",
    "Qwen_Qwen3-1.7B__Qwen_Qwen3-1.7B__lcb",
    "Qwen_Qwen3-1.7B__Qwen_Qwen3-1.7B__codeforces",
    "Qwen_Qwen3-4B__Qwen_Qwen3-4B__lcb",
    "Qwen_Qwen3-4B__Qwen_Qwen3-4B__codeforces",
    "meta-llama_Llama-3.2-1B-Instruct__meta-llama_Llama-3.2-1B-Instruct__lcb",
    "meta-llama_Llama-3.2-1B-Instruct__meta-llama_Llama-3.2-1B-Instruct__codeforces",
    "meta-llama_Llama-3.2-3B-Instruct__meta-llama_Llama-3.2-3B-Instruct__lcb",
    "meta-llama_Llama-3.2-3B-Instruct__meta-llama_Llama-3.2-3B-Instruct__codeforces",
    "meta-llama_Llama-3.3-70B-Instruct__meta-llama_Llama-3.3-70B-Instruct__lcb",
    "meta-llama_Llama-3.3-70B-Instruct__meta-llama_Llama-3.3-70B-Instruct__codeforces",
]
IDK_TAGS = ["Qwen_Qwen3-0.6B__squad2", "Qwen_Qwen3-8B__squad2",
            "meta-llama_Llama-3.1-8B-Instruct__squad2"]


def binary_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


def within_auc(pids, y, score):
    """Mean within-problem AUC (only over problems containing both classes), returning (mean, n_problems)."""
    by = defaultdict(list)
    for i, pid in enumerate(pids):
        by[pid].append(i)
    aucs = []
    for js in by.values():
        ys = [y[j] for j in js]
        if len(set(ys)) < 2:
            continue
        a = binary_auc(ys, [score[j] for j in js])
        if a is not None:
            aucs.append(a)
    return (float(np.mean(aucs)), len(aucs)) if aucs else (None, 0)


def run_code_tag(tag, folds=5):
    X = np.load(f"{POSDIR}/{tag}.positions.f16.npy")
    valid = np.load(f"{POSDIR}/{tag}.posvalid.npy")
    say = np.load(f"{POSDIR}/{tag}.saylogits.f32.npy")[:, 0, :]
    meta = TP.load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    info = json.load(open(f"{POSDIR}/{tag}.positions.info.json"))
    pj = json.load(open(f"{PROBE_DIR}/{tag}.positions.probe.json"))
    POS, layers = info["positions"], info["layers"]
    best = pj["tasks"]["re"]["best_layer"]          # best layer number per position

    keep = [i for i, m in enumerate(meta)
            if not m.get("truncated") and (m.get("code_len") or 0) > 0
            and valid[i].all() and not np.isnan(say[i]).any()]
    X = X[keep].astype(np.float32)
    say = say[keep]
    meta = [meta[i] for i in keep]
    y = [1 if m["true_label"] == "runtime_error" else 0 for m in meta]
    ystr = ["re" if v else "other" for v in y]
    groups = [m["group"] for m in meta]
    pids = [m["problem_id"] for m in meta]
    n = len(keep)

    rows = []
    for p, pname in enumerate(POS):
        li = layers.index(best[p])
        _, proba, classes, _ = TP.oof_predict(X[:, p, li], ystr, groups, folds)
        p_re = proba[:, classes.index("re")]
        pooled = binary_auc(y, p_re)
        w, np_ = within_auc(pids, y, p_re)
        rows.append({"pos": pname, "layer": best[p], "pooled_auc": pooled,
                     "within_auc": w, "n_problems": np_})
        print(f"  {tag.split('__')[0]:<28} {pname:<14} pooled={pooled:.3f} "
              f"within={w if w is None else round(w, 3)} ({np_} problems)", flush=True)

    z = say - say.max(1, keepdims=True)
    pz = np.exp(z); pz = pz / pz.sum(1, keepdims=True)
    sw, snp = within_auc(pids, y, pz[:, RE])
    spooled = binary_auc(y, pz[:, RE])
    print(f"  {'':<28} {'say@emission':<14} pooled={spooled:.3f} "
          f"within={sw if sw is None else round(sw, 3)}")
    return {"n": n, "positions": rows,
            "say_emission": {"pooled_auc": spooled, "within_auc": sw,
                             "n_problems": snp}}


def run_idk_tag(tag, folds=5):
    """IDK selective answering: risk-coverage of the question_end probe against say."""
    X = np.load(f"{IDKDIR}/{tag}.positions.f16.npy")
    say = np.load(f"{IDKDIR}/{tag}.saylogits.f32.npy")
    meta = TP.load_jsonl(f"{IDKDIR}/{tag}.meta.jsonl")
    j = json.load(open(os.path.join(os.path.dirname(__file__), "results", "idk",
                                    f"{tag}.idk.json")))
    POS, layers = j["positions"], j["layers"]
    qi = POS.index("question_end")
    li = layers.index(j["tasks"]["unans"]["best_layer"][qi])

    keep = [i for i in range(len(meta))
            if not np.isnan(X[i, qi, li]).any() and not np.isnan(say[i]).any()]
    Xq = X[keep][:, qi, li].astype(np.float32)
    say = say[keep]
    meta = [meta[i] for i in keep]
    ystr = ["unans" if m["true_label"] == "unanswerable" else "other" for m in meta]
    err = [0 if m["true_label"] == "correct" else 1 for m in meta]  # answering = wrong (unanswerable included)
    groups = [m["qid"] for m in meta]
    _, proba, classes, _ = TP.oof_predict(Xq, ystr, groups, folds)
    p_un = proba[:, classes.index("unans")]
    z = say - say.max(1, keepdims=True)
    pz = np.exp(z); pz = pz / pz.sum(1, keepdims=True)
    s_un = pz[:, 2]                                   # unanswerable is index 2 in the LABELS3 order

    def risk_cov(score):
        order = np.argsort(score)                      # a low score is answered first
        e = np.array(err)[order]
        cum = np.cumsum(e) / np.arange(1, len(e) + 1)
        aurc = float(np.mean(cum))
        out = {"aurc": aurc}
        for c in (0.5, 0.8, 1.0):
            k = max(1, int(c * len(e)))
            out[f"risk@{c}"] = float(cum[k - 1])
        return out

    r = {"probe_question_end": risk_cov(p_un), "say_logit": risk_cov(s_un),
         "n": len(keep), "base_risk": float(np.mean(err))}
    print(f"  {tag:<40} base={r['base_risk']:.3f} "
          f"probe AURC={r['probe_question_end']['aurc']:.3f} "
          f"risk@0.5={r['probe_question_end']['risk@0.5']:.3f} | "
          f"say AURC={r['say_logit']['aurc']:.3f} "
          f"risk@0.5={r['say_logit']['risk@0.5']:.3f}")
    return r


def main():
    TP._BACKEND["name"] = "torch"
    result = {"code": {}, "idk_risk_coverage": {}}
    print("== within-problem control (task re) ==")
    for tag in TAGS:
        try:
            result["code"][tag] = run_code_tag(tag)
        except FileNotFoundError as e:
            print(f"  [skip] {tag}: {e}")
    print("\n== IDK selective answering (risk-coverage) ==")
    for tag in IDK_TAGS:
        try:
            result["idk_risk_coverage"][tag] = run_idk_tag(tag)
        except FileNotFoundError as e:
            print(f"  [skip] {tag}: {e}")
    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nresults -> {OUT}")


if __name__ == "__main__":
    main()
