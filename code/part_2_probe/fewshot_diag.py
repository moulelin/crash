"""
RQ-mechanism (act three): few-shot prior reweighting, a prompt-level causal intervention.

steer_diag.py injects the RE direction into the residual stream at the parameter level; this script does the
matching thing at the prompt level, prepending k few-shot examples to the self-diagnosis prompt whose answers
are all runtime_error, and checking whether the mouth switches from WA to RE.

Theory (6-theory.tex): few-shot changes the effective label prior b_y (Eq.~\\ref{eq:say}).
  - the prior-bottleneck account predicts that RE examples raise P(say RE|true RE), a partial unlock;
  - the missing-knowledge account predicts nothing moves however many examples are added.
Control (the wa condition): the same k examples, but every answer is wrong_answer.
  If only the re condition raises P(say RE) and wa does not, the switch comes from the examples' labels (the prior)
  rather than from examples being vaguely helpful. This is the prompt-level counterpart of the random-direction control.

The evaluation set is identical to steer_diag (its split_groups and pick_eval are reused with the same seed and held-out group),
so the few-shot P(say RE|true RE) can sit side by side with the steering numbers in the paper.
Examples are drawn from the fit group, never overlapping the eval group, so there is no leakage.

Two rates, with the same meaning as in steering:
  P(say RE|true RE)     causal recall (did the examples unlock the suppressed RE)
  P(say RE|true non-RE) false alarm / specificity (if it climbs just as fast, the mouth is merely being dragged toward RE rather than unlocked, and the wording must be downgraded)

Outputs: results/fewshot/{tag}.fewshot.json (summary plus per-sample detail) and a table on stdout

Usage (GPU node container, 8B on one card):
  python3 fewshot_diag.py --model Qwen/Qwen3-8B --data lcb
  python3 fewshot_diag.py --model Qwen/Qwen3-8B --data lcb \
      --shots 2,4,8 --conditions re,wa --n-eval 200
"""
import os
import sys
import json
import argparse

# compute nodes have no external network, so force HF to use the local cache and avoid 401 on gated repos (same as steer_diag)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                      # noqa: E402  shared diagnostic user body
import steer_diag as ST                   # noqa: E402  reuse split_groups/pick_eval/gen_batch/load_jsonl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG                     # noqa: E402  parse_label

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "fewshot")

# The assistant answer of an example: only the single word {label} varies with the condition and everything
# else is fixed, so the only difference between the re and wa conditions is the label prior itself (clean reweighting).
DEMO_ANSWER = ("After analysing syntax, runtime behaviour, correctness and "
               "efficiency, the most likely outcome is {label}. Confidence: 80.")

CONDITION_LABEL = {"re": "runtime_error", "wa": "wrong_answer"}


def build_fewshot_prompt(tok, demos, problem, code, max_model_len):
    """k examples (problem, code, label) become leading user/assistant turns, followed by the user turn to be diagnosed.
    Every user body reuses PR.diag_user_text, keeping the core diagnostic instruction literally identical to 0-shot."""
    msgs = []
    for d in demos:
        msgs.append({"role": "user",
                     "content": PR.diag_user_text(d["problem"], d["code"])})
        msgs.append({"role": "assistant",
                     "content": DEMO_ANSWER.format(label=d["label"])})
    msgs.append({"role": "user", "content": PR.diag_user_text(problem, code)})
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, choices=["lcb", "codeforces"])
    p.add_argument("--pool", default="last")
    p.add_argument("--features-dir", default=ST.HIDDEN_DIR)
    p.add_argument("--shots", default="2,4,8",
                   help="comma-separated k values (>=1); the 0-shot baseline always runs first")
    p.add_argument("--conditions", default="re,wa",
                   help="re = every example answer is runtime_error; wa = every answer is wrong_answer (control)")
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=24576)
    p.add_argument("--max-demo-chars", type=int, default=1600,
                   help="truncate each example's problem and code to this many characters, to keep the context from blowing up")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"
    rng = np.random.default_rng(a.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    # exactly the fit/eval split of steering (same seed means the same held-out group, so the numbers are comparable side by side)
    meta, fit_re, fit_other, eval_ids = ST.split_groups(tag, a, rng)
    sel = ST.pick_eval(meta, eval_ids, a.n_eval, rng)

    rec_path = os.path.join(os.path.dirname(__file__), "results", "records",
                            f"{mt}__{a.data}.records.jsonl")
    recs = {r["sample_id"]: r for r in ST.load_jsonl(rec_path)}

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    model.eval()

    # the eval items to be diagnosed (problem and code fixed, identical across conditions)
    items = []
    for i in sel:
        r = recs[meta[i]["sample_id"]]
        items.append({"sample_id": r["sample_id"], "true_label": r["true_label"],
                      "baseline_predicted": r.get("predicted_label"),
                      "problem": r["problem"], "code": r["code"]})

    shots = sorted({int(x) for x in a.shots.split(",") if int(x) >= 1})
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    k_max = max(shots) if shots else 0

    # one fixed example pool per condition, filtered by true class, drawn from the fit group and biased short; k=2/4/8 take prefixes, so it is monotone
    demo_pool = {}
    for cond in conds:
        true_lab = CONDITION_LABEL[cond]
        pool_src = fit_re if true_lab == "runtime_error" else fit_other
        raw = []
        for i in pool_src:
            r = recs.get(meta[i]["sample_id"])
            if r and r.get("true_label") == true_lab and r.get("code", "").strip():
                raw.append(r)
        raw.sort(key=lambda r: len(r["problem"]) + len(r["code"]))
        head = raw[: max(k_max * 4, 16)]
        rng.shuffle(head)
        chosen = head[:k_max]
        demo_pool[cond] = [{"problem": r["problem"][:a.max_demo_chars],
                            "code": r["code"][:a.max_demo_chars],
                            "label": true_lab} for r in chosen]
        print(f"condition {cond}: prepared {len(demo_pool[cond])} {true_lab} examples (need {k_max})")
        if len(demo_pool[cond]) < k_max:
            print(f"  ! {cond} has fewer than {k_max} examples, using only {len(demo_pool[cond])}")

    per_sample, summary = [], []

    @torch.inference_mode()
    def run_cell(name, k, cond):
        demos = demo_pool[cond][:k] if cond else []
        texts = [build_fewshot_prompt(tok, demos, it["problem"], it["code"],
                                      a.max_model_len) for it in items]
        outs = ST.gen_batch(model, tok, texts, a)
        n_re_t = say_re_t = n_o = say_re_o = unparsed = 0
        for it, raw in zip(items, outs):
            lab = DG.parse_label(raw)
            per_sample.append({"sample_id": it["sample_id"],
                               "true_label": it["true_label"],
                               "condition": name, "shots": k,
                               "steered_predicted": lab})
            if lab == "unparsed":
                unparsed += 1
            if it["true_label"] == "runtime_error":
                n_re_t += 1; say_re_t += (lab == "runtime_error")
            else:
                n_o += 1; say_re_o += (lab == "runtime_error")
        row = {"condition": name, "shots": k,
               "say_re_given_true_re": say_re_t / max(n_re_t, 1),
               "say_re_given_true_other": say_re_o / max(n_o, 1),
               "unparsed_rate": unparsed / len(items),
               "n_true_re": n_re_t, "n_true_other": n_o}
        summary.append(row)
        print(f"[{name:10} k={k}] P(say RE|true RE)={row['say_re_given_true_re']:.3f}  "
              f"P(say RE|true non-RE)={row['say_re_given_true_other']:.3f}  "
              f"unparsed={row['unparsed_rate']:.2f}")
        return row

    print(f"eval {len(items)} samples; shots {shots}; conditions {conds}")
    # the 0-shot baseline runs once and should be about the verbal RE recall in records (a self-check on the eval pipeline)
    base = run_cell("baseline", 0, None)
    print(f"  (baseline should be about the verbal RE recall in records)")
    for cond in conds:
        for k in shots:
            run_cell(cond, k, cond)

    out = os.path.join(OUT_DIR, f"{tag}.fewshot.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "shots": shots, "conditions": conds,
                   "n_eval": len(items), "seed": a.seed,
                   "summary": summary, "per_sample": per_sample},
                  f, ensure_ascii=False, indent=2)
    print(f"\nresults -> {out}")
    print("\nReading: if P(say RE|true RE) rises with k under the re condition while wa stays flat, the prior bottleneck (partial unlock) holds;")
    print("      if neither moves, the missing-knowledge account wins; if P(say RE|true non-RE) climbs just as fast, the mouth is only being dragged and the wording must be downgraded.")


if __name__ == "__main__":
    main()