"""
VB (Verbalization Bottleneck) behavioural experiment: can the unlocked say channel serve as repair feedback.

repair_loop.py already has the T1 (verbal), T2 (probe), and T3 (oracle) arms; the increment here is the TCS arm,
whose feedback is the prior-corrected saylogits label (no training, only label-position logits, so it works black box).
All five arms share one REPAIR template, and the only difference is how accurate the label fed in is:

  T0   no repair (baseline)
  T1   raw verbal: the model's verbal self-diagnosis label (with verbal RE recall near zero, this almost never triggers an RE repair)
  TCS  calibrated say: the argmax of saylogits after honest GroupKFold mean correction
  TP   probe: the OOF 5-class probe label on the ans_pre_label position features
  T3   oracle: the true label (upper bound)

Reading (preregistered): on pass@1 and crashElim, TCS should be significantly above T1 and close to TP.
If it holds, unlocking the say channel has a behavioural payoff and the VB framework closes.

Depends on existing artifacts: records plus the positions/saylogits from extract_positions (run E1 first).
Usage (inside the GPU container):
  python3 repair_cs.py --model Qwen/Qwen3-0.6B --data lcb
"""
import os
import sys
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                     # noqa: E402
import repair_loop as RL                 # noqa: E402  REPAIR_TMPL/HINTS/extract_code
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import sandbox as SB                     # noqa: E402
import data_loaders as DS                # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "repair_cs")
LABELS = PR.LABELS
ARMS = ["T0", "T1", "TCS", "TP", "T3"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def group_folds(groups, k=5, seed=0):
    """Split into k folds by group and return each sample's fold index (shared by honest correction and OOF)."""
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    g2f = {g: i % k for i, g in enumerate(ug)}
    return np.array([g2f[g] for g in groups])


def calibrated_say(say, fold, k=5):
    """Honest GroupKFold mean correction: the out-of-fold mean is the prior, subtracted before argmax. Returns a list of labels."""
    out = [None] * len(say)
    for f in range(k):
        tr = fold != f
        te = np.where(fold == f)[0]
        mu = say[tr].mean(0, keepdims=True)
        cen = say[te] - mu
        for j, i in enumerate(te):
            out[i] = LABELS[int(cen[j].argmax())]
    return out


def probe_oof(X, y, fold, k=5):
    """Out-of-fold 5-class linear probe predictions (sklearn, CPU). X is [n,d]."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    pred = [None] * len(y)
    for f in range(k):
        tr = np.where(fold != f)[0]
        te = np.where(fold == f)[0]
        if len(set(y[i] for i in tr)) < 2:
            for i in te:
                pred[i] = y[tr[0]]
            continue
        clf = Pipeline([("sc", StandardScaler()),
                        ("lr", LogisticRegression(class_weight="balanced",
                                                  max_iter=2000, C=1.0))])
        clf.fit(X[tr], [y[i] for i in tr])
        for i, p in zip(te, clf.predict(X[te])):
            pred[i] = str(p)
    return pred


def _sb_one(args):
    code, item = args
    if not code.strip():
        return "compile_error"
    return SB.run_code(code, item)


def sandbox_par(codes, items, workers):
    print(f"  sandbox: running {len(codes)} programs (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sb_one, zip(codes, items), chunksize=4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="lcb", choices=["lcb", "codeforces"])
    p.add_argument("--n-data", type=int, default=450)
    p.add_argument("--lcb-path", default=None)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--sandbox-workers", type=int, default=24)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"

    # ---- CPU preparation: records, saylogits, positions features, items ----
    recs = load_jsonl(os.path.join(os.path.dirname(__file__), "results", "records",
                                   f"{mt}__{a.data}.records.jsonl"))
    say_all = np.load(f"{POSDIR}/{tag}.saylogits.f32.npy")[:, 0, :]
    Xp = np.load(f"{POSDIR}/{tag}.positions.f16.npy")
    info = json.load(open(f"{POSDIR}/{tag}.positions.info.json"))
    meta = load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    assert [m["sample_id"] for m in meta] == [r["sample_id"] for r in recs], \
        "positions meta is out of order with respect to records"
    pans = info["positions"].index("ans_pre_label")

    # probe layer: t1's best layer at ans_pre_label from the positions probe results; without the file, fall back to a middle layer
    ppath = os.path.join(os.path.dirname(__file__), "results", "positions",
                         f"{tag}.positions.probe.json")
    if os.path.exists(ppath):
        pj = json.load(open(ppath))
        li = info["layers"].index(pj["tasks"]["t1"]["best_layer"][pans])
    else:
        li = len(info["layers"]) // 2
        print(f"[warn] no {ppath}, probe falls back to the middle layer idx={li}")

    items = DS.load_dataset_unified(a.data, a.n_data, a.lcb_path)
    id2item = {it["id"]: it for it in items}

    keep = [i for i, r in enumerate(recs)
            if not r.get("truncated") and r["code"].strip()
            and r["problem_id"] in id2item
            and not np.isnan(say_all[i]).any()]
    recs = [recs[i] for i in keep]
    say = say_all[keep]
    Xa = Xp[keep][:, pans, li, :].astype(np.float32)
    n = len(recs)
    groups = [r["group"] for r in recs]
    y_true = [r["true_label"] for r in recs]
    n_crash = sum(t == "runtime_error" for t in y_true)
    print(f"{tag}: {n} candidates, {n_crash} true crashes, probe layer={info['layers'][li]}")

    fold = group_folds(groups, a.folds, a.seed)
    cs_lab = calibrated_say(say, fold, a.folds)
    tp_lab = probe_oof(Xa, y_true, fold, a.folds)

    # hint label per arm (None means no repair is triggered)
    def arm_hint(arm, i):
        r = recs[i]
        if arm == "T0":
            return None
        lab = {"T1": r.get("predicted_label"), "TCS": cs_lab[i],
               "TP": tp_lab[i], "T3": r["true_label"]}[arm]
        if lab is None or lab == "passed" or lab not in RL.HINTS:
            return None
        return lab

    from collections import Counter
    for arm in ARMS[1:]:
        cnt = Counter(arm_hint(arm, i) for i in range(n))
        print(f"  {arm} triggered {n - cnt[None]}/{n} | hint distribution "
              f"{ {k: v for k, v in cnt.items() if k} }")

    # ---- generation (deduplicated union) ----
    need = sorted({(recs[i]["sample_id"], arm_hint(arm, i))
                   for arm in ARMS[1:] for i in range(n)
                   if arm_hint(arm, i) is not None})
    print(f"{len(need)} repairs needed after dedup")
    sid2i = {r["sample_id"]: i for i, r in enumerate(recs)}

    from vllm import LLM, SamplingParams, TokensPrompt
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    cap = a.max_model_len - a.max_new_tokens

    def as_prompt(text):
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) > cap:
            ids = ids[-cap:]
        return TokensPrompt(prompt_token_ids=ids)

    llm = LLM(model=a.model, tensor_parallel_size=a.tp, trust_remote_code=True,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              dtype="bfloat16")
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, seed=a.seed)
    texts = [as_prompt(PR.build_chat(tok, RL.REPAIR_TMPL.format(
                hint=RL.HINTS[hk], problem=recs[sid2i[sid]]["problem"],
                code=recs[sid2i[sid]]["code"])))
             for sid, hk in need]
    outs = llm.generate(texts, sp)
    rcode = {k: RL.extract_code(o.outputs[0].text) for k, o in zip(need, outs)}

    # ---- sandbox evaluation of the repairs ----
    keys = list(rcode)
    labs = sandbox_par([rcode[k] for k in keys],
                       [id2item[recs[sid2i[k[0]]]["problem_id"]] for k in keys],
                       a.sandbox_workers)
    rlab = dict(zip(keys, labs))

    # ---- summary ----
    def final_label(arm, i):
        hk = arm_hint(arm, i)
        if hk is None:
            return y_true[i]
        return rlab.get((recs[i]["sample_id"], hk), y_true[i])

    finals = {arm: [final_label(arm, i) for i in range(n)] for arm in ARMS}

    def agg(fl):
        pa = sum(l == "passed" for l in fl) / n
        cf = sum(1 for i in range(n) if y_true[i] == "runtime_error"
                 and fl[i] == "passed") / max(n_crash, 1)
        ce = sum(1 for i in range(n) if y_true[i] == "runtime_error"
                 and fl[i] != "runtime_error") / max(n_crash, 1)
        br = sum(1 for i in range(n) if y_true[i] == "passed"
                 and fl[i] != "passed") / max(sum(t == "passed" for t in y_true), 1)
        return {"pass@1": pa, "crash_fix": cf, "crash_elim": ce, "break_rate": br}

    summary = {arm: agg(finals[arm]) for arm in ARMS}
    for arm in ARMS[1:]:
        summary[arm]["n_trigger"] = sum(arm_hint(arm, i) is not None for i in range(n))

    # paired bootstrap: pass@1 and crash_elim differences between the key arms
    rng = np.random.default_rng(a.seed)

    def boot(delta_fn, B=2000):
        ds = [delta_fn(rng.integers(0, n, n)) for _ in range(B)]
        lo, hi = np.percentile(ds, [2.5, 97.5])
        return {"mean": float(np.mean(ds)), "ci95": [float(lo), float(hi)]}

    def d_pass(a1, a2):
        return lambda bs: (np.mean([finals[a1][i] == "passed" for i in bs]) -
                           np.mean([finals[a2][i] == "passed" for i in bs]))

    def d_elim(a1, a2):
        def f(bs):
            cs = [i for i in bs if y_true[i] == "runtime_error"]
            if not cs:
                return 0.0
            return (np.mean([finals[a1][i] != "runtime_error" for i in cs]) -
                    np.mean([finals[a2][i] != "runtime_error" for i in cs]))
        return f

    stats = {"TCS_vs_T1": {"pass@1": boot(d_pass("TCS", "T1")),
                           "crash_elim": boot(d_elim("TCS", "T1"))},
             "TP_vs_TCS": {"pass@1": boot(d_pass("TP", "TCS")),
                           "crash_elim": boot(d_elim("TP", "TCS"))},
             "T3_vs_TP": {"pass@1": boot(d_pass("T3", "TP")),
                          "crash_elim": boot(d_elim("T3", "TP"))}}

    result = {"tag": tag, "n": n, "n_crash": n_crash,
              "probe_layer": info["layers"][li], "summary": summary, "stats": stats,
              "hint_acc": {arm: float(np.mean([arm_hint(arm, i) == y_true[i]
                                               for i in range(n)
                                               if y_true[i] != "passed"]))
                           for arm in ARMS[1:]}}
    out = os.path.join(a.out_dir, f"{tag}.repair_cs.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(os.path.join(a.out_dir, f"{tag}.repair_cs.percand.jsonl"),
              "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"sample_id": recs[i]["sample_id"], "true": y_true[i],
                                "verbal": recs[i].get("predicted_label"),
                                "cs": cs_lab[i], "probe": tp_lab[i],
                                **{f"final_{arm}": finals[arm][i] for arm in ARMS}},
                               ensure_ascii=False) + "\n")

    print(f"\n== VB repair {tag} | n={n} crash={n_crash} ==")
    print(f"{'arm':5} {'pass@1':>7} {'crashFix':>9} {'crashElim':>10} "
          f"{'break':>6} {'trig':>5}")
    for arm in ARMS:
        s = summary[arm]
        print(f"{arm:5} {s['pass@1']:7.3f} {s['crash_fix']:9.3f} "
              f"{s['crash_elim']:10.3f} {s['break_rate']:6.3f} "
              f"{s.get('n_trigger', 0):5d}")
    print("hint accuracy (non-passed samples):",
          {k: round(v, 3) for k, v in result["hint_acc"].items()})
    for k, v in stats.items():
        print(f"{k}: d_pass={v['pass@1']['mean']:+.3f} CI{v['pass@1']['ci95']} "
              f"d_elim={v['crash_elim']['mean']:+.3f} CI{v['crash_elim']['ci95']}")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
