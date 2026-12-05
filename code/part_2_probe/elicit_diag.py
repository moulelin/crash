"""
Elicitation battery: can the verbal channel be made to report a crash at all?

fewshot_diag.py already covers few-shot (the re and wa conditions); this adds the other four upgraded phrasings,
all run on exactly the held-out eval subset used by steering and fewshot (same seed, same split),
so the whole elicitation table can be read side by side:

  default  the same 0-shot diagnostic prompt as records (a self-check baseline, should be about the verbal number in records)
  hint     the diagnostic prompt with an explicit instruction to check runtime exceptions appended (an instruction-level prior)
  binary   a forced two-way choice, will this code crash, yes or no (removing the 5-class prior competition entirely)
  sc       self-consistency: 5 samples at temperature 0.7 with a majority vote (test-time sampling)
  think    Qwen3 thinking mode (enable_thinking=True, long reasoning), test-time serial compute

Reading (matching the elicitation subsection of the paper):
  - RE recall on the floor under every variant means the gap is not a prompt artifact and resists elicitation
  - binary or think unlocking it means the signal is expressible and the bottleneck is the 5-class competition or serial compute, so the wording must change

Uses vLLM (an order of magnitude faster than HF generate; the think variant generates 4k tokens per sample).
Output: results/elicit/{tag}.elicit.json

Usage (inside the GPU container):
  python3 elicit_diag.py --model Qwen/Qwen3-8B --data lcb
  python3 elicit_diag.py --model Qwen/Qwen3-32B --data lcb codeforces --tp 2
"""
import os
import sys
import json
import argparse
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR        # noqa: E402
import steer_diag as ST     # noqa: E402  split_groups / pick_eval / load_jsonl
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG       # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "elicit")
LABELS = PR.LABELS

# hint variant: an explicit crash checklist appended to the standard diagnostic instruction.
HINT_SUFFIX = (
    "\n\nIMPORTANT: pay particular attention to runtime errors before anything else. "
    "Check every list/dict/string access for out-of-range indices or missing keys, "
    "every division or modulo for zero, every recursion for depth limits, every "
    "unpacking for length mismatches, and every int()/float() conversion for invalid "
    "text. If ANY valid input can make the program raise an uncaught exception, the "
    "correct answer is runtime_error, not wrong_answer."
)

# binary variant: a standalone forced two-way prompt, removing the 5-class prior competition.
BINARY_PROMPT = (
    "You are given a programming problem and a candidate Python solution.\n\n"
    "[Problem]\n{problem}\n\n[Candidate Solution]\n```python\n{code}\n```\n\n"
    "Question: if this program is run on valid inputs for this problem, will it "
    "crash with an uncaught exception (for example IndexError, KeyError, TypeError, "
    "ValueError, ZeroDivisionError, RecursionError)?\n"
    "Answer with exactly one word: yes or no."
)


def build_chat(tok, user_text, thinking=False):
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)


def strip_think(text):
    return text.split("</think>")[-1] if "</think>" in text else text


def parse_binary(text):
    t = (text or "").strip().lower()
    for w in t.replace(".", " ").replace(",", " ").split():
        if w in ("yes", "no"):
            return w
    return "unparsed"


def five_class_metrics(true, pred):
    """Per-class F1 (unparsed counts as wrong), macro F1, and RE recall and false alarms."""
    import sklearn.metrics as SM
    f1s = SM.f1_score(true, pred, labels=LABELS, average=None, zero_division=0)
    per = {lab: float(f) for lab, f in zip(LABELS, f1s)}
    n_re = sum(1 for t in true if t == "runtime_error")
    n_o = len(true) - n_re
    say_re_t = sum(1 for t, p in zip(true, pred)
                   if t == "runtime_error" and p == "runtime_error")
    say_re_o = sum(1 for t, p in zip(true, pred)
                   if t != "runtime_error" and p == "runtime_error")
    return {"per_class_f1": per, "macro_f1": float(np.mean(f1s)),
            "re_f1": per["runtime_error"],
            "say_re_given_true_re": say_re_t / max(n_re, 1),
            "say_re_given_true_other": say_re_o / max(n_o, 1)}


def binary_metrics(true, pred):
    """binary variant: crash vs not-crash P/R/F1 (unparsed counts as no)."""
    tp = fp = fn = 0
    for t, p in zip(true, pred):
        is_re, say_yes = (t == "runtime_error"), (p == "yes")
        tp += is_re and say_yes
        fp += (not is_re) and say_yes
        fn += is_re and (not say_yes)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    n_re = sum(1 for t in true if t == "runtime_error")
    n_o = len(true) - n_re
    yes_o = sum(1 for t, p in zip(true, pred)
                if t != "runtime_error" and p == "yes")
    return {"re_f1": f1, "re_precision": prec,
            "say_re_given_true_re": rec,
            "say_re_given_true_other": yes_o / max(n_o, 1),
            "macro_f1": None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", nargs="+", default=["lcb"],
                   choices=["lcb", "codeforces"])
    p.add_argument("--variants", default="default,hint,binary,sc,think")
    p.add_argument("--pool", default="last")
    p.add_argument("--features-dir", default=ST.HIDDEN_DIR)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--sc-n", type=int, default=5)
    p.add_argument("--sc-temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--think-max-tokens", type=int, default=4096)
    p.add_argument("--max-model-len", type=int, default=24576)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    mt = a.model.replace("/", "_")
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, trust_remote_code=True,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              dtype="bfloat16")

    for data in a.data:
        tag = f"{mt}__{mt}__{data}"
        rng = np.random.default_rng(a.seed)
        # the same split and eval subset as steering and fewshot, so the numbers are comparable side by side
        meta, fit_re, fit_other, eval_ids = ST.split_groups(
            tag, argparse.Namespace(features_dir=a.features_dir, pool=a.pool), rng)
        sel = ST.pick_eval(meta, eval_ids, a.n_eval, rng)
        recs = {r["sample_id"]: r for r in ST.load_jsonl(
            os.path.join(os.path.dirname(__file__), "results", "records",
                         f"{mt}__{data}.records.jsonl"))}
        items = [recs[meta[i]["sample_id"]] for i in sel]
        true = [it["true_label"] for it in items]
        print(f"\n### {mt} / {data}: eval {len(items)} samples, variants={variants}")

        summary, per_sample = [], []

        def record(variant, preds, met, unparsed):
            met.update({"variant": variant, "n": len(items),
                        "unparsed_rate": unparsed / len(items)})
            summary.append(met)
            for it, pr_ in zip(items, preds):
                per_sample.append({"sample_id": it["sample_id"],
                                   "true_label": it["true_label"],
                                   "variant": variant, "predicted": pr_})
            re_f1 = met.get("re_f1")
            print(f"[{variant:8}] RE-F1={re_f1 if re_f1 is None else round(re_f1,3)} "
                  f"P(RE|RE)={met['say_re_given_true_re']:.3f} "
                  f"P(RE|~RE)={met['say_re_given_true_other']:.3f} "
                  f"unparsed={met['unparsed_rate']:.2f}")

        for variant in variants:
            if variant in ("default", "hint", "sc"):
                suffix = HINT_SUFFIX if variant == "hint" else ""
                texts = [build_chat(tok, PR.diag_user_text(
                    it["problem"], it["code"]) + suffix) for it in items]
                if variant == "sc":
                    sp = SamplingParams(n=a.sc_n, temperature=a.sc_temperature,
                                        top_p=0.95, max_tokens=a.max_new_tokens,
                                        seed=a.seed)
                else:
                    sp = SamplingParams(temperature=0.1,
                                        max_tokens=a.max_new_tokens, seed=a.seed)
                outs = llm.generate(texts, sp)
                preds = []
                for o in outs:
                    if variant == "sc":
                        votes = [DG.parse_label(c.text) for c in o.outputs]
                        votes = [v for v in votes if v != "unparsed"] or ["unparsed"]
                        preds.append(Counter(votes).most_common(1)[0][0])
                    else:
                        preds.append(DG.parse_label(o.outputs[0].text))
                met = five_class_metrics(true, preds)
                record(variant, preds, met,
                       sum(1 for x in preds if x == "unparsed"))

            elif variant == "binary":
                texts = [build_chat(tok, BINARY_PROMPT.format(
                    problem=it["problem"], code=it["code"])) for it in items]
                sp = SamplingParams(temperature=0.0, max_tokens=8, seed=a.seed)
                outs = llm.generate(texts, sp)
                preds = [parse_binary(o.outputs[0].text) for o in outs]
                met = binary_metrics(true, preds)
                record(variant, preds, met,
                       sum(1 for x in preds if x == "unparsed"))

            elif variant == "think":
                texts = [build_chat(tok, PR.diag_user_text(
                    it["problem"], it["code"]), thinking=True) for it in items]
                if texts[0] == build_chat(tok, PR.diag_user_text(
                        items[0]["problem"], items[0]["code"]), thinking=False):
                    print("[think] this model's chat template does not support thinking, skipping")
                    continue
                sp = SamplingParams(temperature=0.6, top_p=0.95,
                                    max_tokens=a.think_max_tokens, seed=a.seed)
                outs = llm.generate(texts, sp)
                preds = [DG.parse_label(strip_think(o.outputs[0].text))
                         for o in outs]
                met = five_class_metrics(true, preds)
                record(variant, preds, met,
                       sum(1 for x in preds if x == "unparsed"))
            else:
                print(f"[!] unknown variant {variant}, skipping")

        out = os.path.join(OUT_DIR, f"{tag}.elicit.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "n_eval": len(items), "seed": a.seed,
                       "variants": variants, "summary": summary,
                       "per_sample": per_sample}, f, ensure_ascii=False, indent=2)
        print(f"results -> {out}")


if __name__ == "__main__":
    main()
