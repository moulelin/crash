"""
Tiny-LoRA cure experiment: can a few hundred SFT examples that say crash out loud close the runtime-error gap?

A direct causal test of the label-prior and data-starvation accounts (the data-side experiment proposed in 6-discussion):
  - training data comes from another author's code (by default the Llama-3.1-8B records, class balanced),
    and the assistant target states the sandbox ground-truth label in a fixed phrasing, so it teaches only the willingness to say it and leaks nothing into eval.
  - one LoRA per n in {50, 200, 1000}, plus a control condition with the same n but every RE sample removed
    (if the control also lifts RE recall it is mere format adaptation; if only the re condition lifts it, the RE labels themselves are the cure).
  - eval uses the same held-out subset as steering/fewshot/elicit (same seed, same split), so the numbers sit side by side.

Reading:
  - unlocked already at n=200 (RE F1 recovers substantially with controlled false alarms) means the data-starvation account holds and yields an actionable prescription;
  - nothing moves even at n=1000 means the gap runs deeper than the label prior, and the decodable-not-expressible wording is upgraded.

Outputs: results/cure/{target}__{cond}__n{n}__{data}.json plus a summary on stdout

Usage (inside the GPU container, one H100 is enough for an 8B LoRA):
  python3 cure_sft.py --model Qwen/Qwen3-8B
  python3 cure_sft.py --model Qwen/Qwen3-8B --n-list 50,200,1000 --conditions re,norel
"""
import os
import sys
import json
import argparse
import random

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR       # noqa: E402
import steer_diag as ST    # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG      # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "cure")
LABELS = PR.LABELS

# Same phrasing as fewshot_diag.DEMO_ANSWER: only the label word varies across samples, so what is taught is the label rather than the wording.
TARGET_ANSWER = ("After analysing syntax, runtime behaviour, correctness and "
                 "efficiency, the most likely outcome is {label}. Confidence: 80.")


def build_sft_pool(source_records, max_chars, rng):
    """SFT pool bucketed by class (truncated and empty-code samples removed)."""
    buckets = {lab: [] for lab in LABELS}
    for path in source_records:
        for r in ST.load_jsonl(path):
            if r.get("truncated") or not r.get("code", "").strip():
                continue
            if r["true_label"] in buckets:
                buckets[r["true_label"]].append(
                    {"problem": r["problem"][:max_chars],
                     "code": r["code"][:max_chars],
                     "label": r["true_label"]})
    for lab in LABELS:
        rng.shuffle(buckets[lab])
        print(f"SFT pool {lab}: {len(buckets[lab])}")
    return buckets


def sample_sft(buckets, n, condition, rng):
    """re condition: 5 classes balanced. norel condition (control): the same n with 0 RE and the other 4 classes balanced."""
    labs = LABELS if condition == "re" else [l for l in LABELS
                                             if l != "runtime_error"]
    per = max(1, n // len(labs))
    out = []
    for lab in labs:
        out += buckets[lab][:per]
    rng.shuffle(out)
    return out[:n]


def encode_example(tok, ex, max_len):
    """user = the diagnostic prompt, assistant = the ground-truth phrasing; loss is computed on assistant tokens only."""
    user = PR.diag_user_text(ex["problem"], ex["code"])
    msgs_p = [{"role": "user", "content": user}]
    msgs_f = msgs_p + [{"role": "assistant",
                        "content": TARGET_ANSWER.format(label=ex["label"])}]
    try:
        ptext = tok.apply_chat_template(msgs_p, tokenize=False,
                                        add_generation_prompt=True,
                                        enable_thinking=False)
        ftext = tok.apply_chat_template(msgs_f, tokenize=False,
                                        enable_thinking=False)
    except TypeError:
        ptext = tok.apply_chat_template(msgs_p, tokenize=False,
                                        add_generation_prompt=True)
        ftext = tok.apply_chat_template(msgs_f, tokenize=False)
    pids = tok(ptext, add_special_tokens=False)["input_ids"]
    fids = tok(ftext, add_special_tokens=False)["input_ids"][:max_len]
    labels = list(fids)
    for i in range(min(len(pids), len(labels))):
        labels[i] = -100
    return fids, labels


def train_lora(model_id, sft, tok, a):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    enc = [encode_example(tok, ex, a.max_len) for ex in sft]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr)
    model.train()
    step = 0
    pad = tok.pad_token_id or tok.eos_token_id
    idx = list(range(len(enc)))
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(idx)
        for s in range(0, len(idx), a.batch_size):
            batch = [enc[i] for i in idx[s: s + a.batch_size]]
            ml = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), ml), pad, dtype=torch.long)
            lab = torch.full((len(batch), ml), -100, dtype=torch.long)
            att = torch.zeros((len(batch), ml), dtype=torch.long)
            for j, (fi, la) in enumerate(batch):
                ids[j, :len(fi)] = torch.tensor(fi)
                lab[j, :len(la)] = torch.tensor(la)
                att[j, :len(fi)] = 1
            out = model(input_ids=ids.cuda(), attention_mask=att.cuda(),
                        labels=lab.cuda())
            (out.loss / a.grad_accum).backward()
            if (step + 1) % a.grad_accum == 0:
                opt.step(); opt.zero_grad()
            if step % 20 == 0:
                print(f"  ep{ep} step{step} loss={out.loss.item():.4f}", flush=True)
            step += 1
    model.eval()
    return model


def eval_model(model, tok, a, data, cond_name):
    """Run the standard 0-shot diagnosis on the same eval subset as steering/fewshot/elicit."""
    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{data}"
    # Keep the held-out set fixed while varying the training seed.  Otherwise a
    # multi-seed comparison conflates adapter variance with evaluation-set
    # variance.
    rng = np.random.default_rng(a.eval_seed)
    meta, _, _, eval_ids = ST.split_groups(
        tag, argparse.Namespace(features_dir=a.features_dir, pool=a.pool), rng)
    sel = ST.pick_eval(meta, eval_ids, a.n_eval, rng)
    recs = {r["sample_id"]: r for r in ST.load_jsonl(
        os.path.join(os.path.dirname(__file__), "results", "records",
                     f"{mt}__{data}.records.jsonl"))}
    items = [recs[meta[i]["sample_id"]] for i in sel]
    texts = [PR.build_diag_prompt(tok, it["problem"], it["code"])
             for it in items]
    gen_args = argparse.Namespace(batch_size=a.eval_batch_size,
                                  max_model_len=a.max_len,
                                  max_new_tokens=256)
    outs = ST.gen_batch(model, tok, texts, gen_args)
    preds = [DG.parse_label(o) for o in outs]
    true = [it["true_label"] for it in items]

    import sklearn.metrics as SM
    f1s = SM.f1_score(true, preds, labels=LABELS, average=None, zero_division=0)
    per = {lab: float(f) for lab, f in zip(LABELS, f1s)}
    n_re = sum(1 for t in true if t == "runtime_error")
    say_re_t = sum(1 for t, p in zip(true, preds)
                   if t == p == "runtime_error")
    say_re_o = sum(1 for t, p in zip(true, preds)
                   if t != "runtime_error" and p == "runtime_error")
    res = {"condition": cond_name, "data": data, "n_eval": len(items),
           "per_class_f1": per, "macro_f1": float(np.mean(f1s)),
           "re_f1": per["runtime_error"], "wa_f1": per["wrong_answer"],
           "say_re_given_true_re": say_re_t / max(n_re, 1),
           "say_re_given_true_other": say_re_o / max(len(true) - n_re, 1),
           "unparsed_rate": sum(1 for x in preds if x == "unparsed") / len(preds),
           "per_sample": [{"sample_id": it["sample_id"], "true": t, "pred": p}
                          for it, t, p in zip(items, true, preds)]}
    print(f"[{cond_name:14} / {data}] RE-F1={res['re_f1']:.3f} "
          f"P(RE|RE)={res['say_re_given_true_re']:.3f} "
          f"P(RE|~RE)={res['say_re_given_true_other']:.3f} "
          f"macroF1={res['macro_f1']:.3f} WA-F1={res['wa_f1']:.3f}")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B", help="the model being cured")
    p.add_argument("--source-records", nargs="+", default=None,
                   help="records the SFT data comes from (Llama-3.1-8B on lcb+codeforces by default)")
    p.add_argument("--n-list", default="50,200,1000")
    p.add_argument("--conditions", default="re,norel",
                   help="re = 5 classes balanced including RE; norel = the same n with 0 RE (control)")
    p.add_argument("--eval-data", nargs="+", default=["lcb", "codeforces"])
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--pool", default="last")
    p.add_argument("--features-dir", default=ST.HIDDEN_DIR)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-chars", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-seed", type=int, default=0,
                   help="held-out split seed (fixed across training seeds)")
    p.add_argument("--output-dir", default=OUT_DIR)
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    from transformers import AutoTokenizer

    os.makedirs(a.output_dir, exist_ok=True)
    here = os.path.dirname(__file__)
    if not a.source_records:
        a.source_records = [
            os.path.join(here, "results", "records",
                         "meta-llama_Llama-3.1-8B-Instruct__lcb.records.jsonl"),
            os.path.join(here, "results", "records",
                         "meta-llama_Llama-3.1-8B-Instruct__codeforces.records.jsonl")]

    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    buckets = build_sft_pool(a.source_records, a.max_chars, rng)
    mt = a.model.replace("/", "_")

    # base (n=0) reference
    all_results = []
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=True)
    base.eval()
    for data in a.eval_data:
        all_results.append({**eval_model(base, tok, a, data, "base__n0"),
                            "n_sft": 0})
    del base
    torch.cuda.empty_cache()

    n_list = [int(x) for x in a.n_list.split(",")]
    conds = [c.strip() for c in a.conditions.split(",")]
    for cond in conds:
        for n in n_list:
            name = f"{cond}__n{n}"
            print(f"\n===== training {name} =====")
            sft = sample_sft(buckets, n, cond, random.Random(a.seed))
            print(f"SFT {len(sft)} examples: "
                  f"{ {l: sum(1 for e in sft if e['label']==l) for l in LABELS} }")
            model = train_lora(a.model, sft, tok, a)
            for data in a.eval_data:
                r = {**eval_model(model, tok, a, data, name),
                     "n_sft": len(sft), "requested_n_sft": n,
                     "train_seed": a.seed, "eval_seed": a.eval_seed}
                all_results.append(r)
                seed_tag = "" if a.seed == 0 else f"__seed{a.seed}"
                out = os.path.join(
                    a.output_dir, f"{mt}__{name}__{data}{seed_tag}.json")
                json.dump(r, open(out, "w", encoding="utf-8"),
                          ensure_ascii=False, indent=2)
            del model
            torch.cuda.empty_cache()

    seed_tag = "" if a.seed == 0 else f"__seed{a.seed}"
    summ = os.path.join(a.output_dir, f"{mt}{seed_tag}.cure_summary.json")
    slim = [{k: v for k, v in r.items() if k != "per_sample"}
            for r in all_results]
    json.dump({"model": a.model, "seed": a.seed,
               "eval_seed": a.eval_seed, "results": slim},
              open(summ, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nsummary -> {summ}")
    print("Reading: RE-F1 recovering under re while norel stays flat means the data-starvation account holds;"
          " neither moving means the gap runs deeper than the label prior.")


if __name__ == "__main__":
    main()
