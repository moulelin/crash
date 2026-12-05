"""
Phase-2 priority 4: the dose-response curve of feedback precision (the full shape of the precision elasticity).

repair_cs found that on 0.6B, TCS (28.8% accurate) captures 84% of the oracle effect, while on 8B the oracle is
nearly twice TCS. This script turns hint accuracy into a controlled independent variable:

  the trigger set is fixed to the truly non-passed samples (oracle triggering), and only the label content is manipulated:
    acc100      the true label
    acc75/50/25 replace the label with another failure class (uniformly) with probability 0.25/0.5/0.75
    acc0        always replace with another failure class
    adv         adversarial direction: the fixed wrong mapping re->wa, wa->re, ce->to, to->ce
    generic     no class information (RL.HINTS['generic']), so the trigger points nowhere

Reading: the shape of crashElim against accuracy (linear, step, or saturating), plus adv against generic,
separates feedback carrying information from feedback merely triggering a rewrite.

Usage (inside the GPU container): python3 repair_ladder.py --model Qwen/Qwen3-8B --data lcb
"""
import os
import sys
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR           # noqa: E402
import repair_loop as RL       # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import sandbox as SB           # noqa: E402
import data_loaders as DS      # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "repair_ladder")
FAIL = ["compile_error", "runtime_error", "wrong_answer", "timeout"]
ADV = {"runtime_error": "wrong_answer", "wrong_answer": "runtime_error",
       "compile_error": "timeout", "timeout": "compile_error"}
ARMS = ["acc100", "acc75", "acc50", "acc25", "acc0", "adv", "generic"]


def _sb_one(args):
    code, item = args
    if not code.strip():
        return "compile_error"
    return SB.run_code(code, item)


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
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"
    recs = [json.loads(l) for l in open(os.path.join(
        os.path.dirname(__file__), "results", "records",
        f"{mt}__{a.data}.records.jsonl"), encoding="utf-8")]
    items = DS.load_dataset_unified(a.data, a.n_data, a.lcb_path)
    id2item = {it["id"]: it for it in items}
    recs = [r for r in recs if not r.get("truncated") and r["code"].strip()
            and r["problem_id"] in id2item]
    y_true = [r["true_label"] for r in recs]
    n = len(recs)
    trig = [i for i in range(n) if y_true[i] != "passed" and y_true[i] in RL.HINTS]
    n_crash = sum(y_true[i] == "runtime_error" for i in trig)
    print(f"{tag}: {n} candidates, trigger set {len(trig)}, of which {n_crash} truly crash")

    def corrupt(lab, keep_p):
        if rng.random() < keep_p:
            return lab
        return FAIL[rng.choice([j for j in range(4) if FAIL[j] != lab])]

    arm_lab = {}
    for arm in ARMS:
        if arm == "generic":
            arm_lab[arm] = {i: "generic" for i in trig}
        elif arm == "adv":
            arm_lab[arm] = {i: ADV[y_true[i]] for i in trig}
        else:
            kp = int(arm[3:]) / 100.0
            arm_lab[arm] = {i: corrupt(y_true[i], kp) for i in trig}
    for arm in ARMS:
        acc = np.mean([arm_lab[arm][i] == y_true[i] for i in trig])
        print(f"  {arm:<8} realised hint accuracy {acc:.3f}")

    # ---- generation (deduplicated union) ----
    need = sorted({(recs[i]["sample_id"], arm_lab[arm][i])
                   for arm in ARMS for i in trig})
    print(f"{len(need)} repairs needed after dedup")
    sid2i = {r["sample_id"]: i for i, r in enumerate(recs)}

    from vllm import LLM, SamplingParams, TokensPrompt
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    cap = a.max_model_len - a.max_new_tokens

    def as_prompt(text):
        ids = tok(text, add_special_tokens=False).input_ids
        return TokensPrompt(prompt_token_ids=ids[-cap:] if len(ids) > cap else ids)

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

    keys = list(rcode)
    print(f"sandbox: running {len(keys)} programs (workers={a.sandbox_workers})", flush=True)
    with ProcessPoolExecutor(max_workers=a.sandbox_workers) as ex:
        labs = list(ex.map(_sb_one,
                           [(rcode[k], id2item[recs[sid2i[k[0]]]["problem_id"]])
                            for k in keys], chunksize=4))
    rlab = dict(zip(keys, labs))

    # ---- summary: one curve point per arm ----
    def agg(arm):
        fl = list(y_true)
        for i in trig:
            fl[i] = rlab.get((recs[i]["sample_id"], arm_lab[arm][i]), y_true[i])
        pa = sum(l == "passed" for l in fl) / n
        cs = [i for i in trig if y_true[i] == "runtime_error"]
        ce = sum(fl[i] != "runtime_error" for i in cs) / max(len(cs), 1)
        cfx = sum(fl[i] == "passed" for i in cs) / max(len(cs), 1)
        return {"pass@1": pa, "crash_elim": ce, "crash_fix": cfx,
                "hint_acc": float(np.mean([arm_lab[arm][i] == y_true[i]
                                           for i in trig]))}

    base = sum(l == "passed" for l in y_true) / n
    summary = {arm: agg(arm) for arm in ARMS}
    result = {"tag": tag, "n": n, "n_trigger": len(trig), "n_crash": n_crash,
              "base_pass@1": base, "arms": summary}
    out = os.path.join(OUT_DIR, f"{tag}.ladder.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"\n== dose response {tag} | trigger {len(trig)} true crashes {n_crash} | baseline pass@1={base:.3f} ==")
    print(f"{'arm':<8} {'hintAcc':>8} {'pass@1':>7} {'crashElim':>10} {'crashFix':>9}")
    for arm in ARMS:
        s = summary[arm]
        print(f"{arm:<8} {s['hint_acc']:>8.3f} {s['pass@1']:>7.3f} "
              f"{s['crash_elim']:>10.3f} {s['crash_fix']:>9.3f}")
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
