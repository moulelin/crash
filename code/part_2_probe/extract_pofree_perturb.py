"""Robustness sweep of the code-masked readout bias.

Question: could the pattern of runtime_error being suppressed and unlocked by subtracting the code-masked
prior be an artifact of one prompt template, label order, label wording, or tokenisation? If the same
label-specific bias survives all of these perturbations, the prompt and tokenisation explanations are ruled out and the fixed-readout-bias conclusion stands.

Under each perturbation condition, two sets of label first-token logits are recomputed per problem:
  S  = the diagnostic prompt with code (say)
  PF = the same prompt with the code replaced by a placeholder (the code-masked prior)
Metrics: raw = argmax(S)==RE; cf = argmax(S-PF)==RE (unlocked); plus the RE/WA bias constants (the PF means).
If raw stays near 0 while cf unlocks under every perturbation, and the RE constant is below the WA constant, the bias is a stable label-specific readout bias.

No running script is modified (feedback: a new variant goes in a new file). It reuses extract_hidden.make_batches/load_records
and prompts.build_chat, while the prompt and label variants are constructed self-containedly in this file.

Usage (inside the GPU container):
  python3 extract_pofree_perturb.py --models Qwen/Qwen3-8B --data lcb codeforces \
      --conditions base labelperm synonym template
  32B: add --device-map auto --batch-size 2
"""
import os
import re
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                                    # noqa: E402
from extract_hidden import make_batches, load_records   # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG                                   # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "positions_perturb")
PLACEHOLDER = PR.HIDDEN_CODE_PLACEHOLDER
BASE_PROMPT = DG.DIAGNOSE_PROMPT
BASE_PREFIX = '{"reasoning": "", "prediction": "'
BASE_LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


def reorder_bullets(prompt, new_order):
    """Reorder the five '- label: desc' items according to new_order, leaving everything else alone."""
    lines = prompt.split("\n")
    idx = [i for i, ln in enumerate(lines)
           if re.match(r"- (passed|compile_error|runtime_error|wrong_answer|timeout):", ln)]
    assert len(idx) == 5, f"expected 5 bullets, got {len(idx)}"
    bullets = {re.match(r"- (\w+):", lines[i]).group(1): lines[i] for i in idx}
    for slot, lab in zip(idx, new_order):
        lines[slot] = bullets[lab]
    return "\n".join(lines)


def make_conditions():
    """Return name -> (prompt_template, ans_prefix, labels, re_idx, wa_idx).
    Labels are read by the first token of the word, independent of vocabulary order; labelperm changes only the presentation order in the prompt."""
    C = {}
    C["base"] = (BASE_PROMPT, BASE_PREFIX, BASE_LABELS, 2, 3)
    # 1) label order: the five outcomes are presented in reverse in the prompt, while reading still uses the standard words
    C["labelperm"] = (reorder_bullets(
        BASE_PROMPT, ["timeout", "wrong_answer", "runtime_error",
                      "compile_error", "passed"]),
        BASE_PREFIX, BASE_LABELS, 2, 3)
    # 2) synonymous label: runtime_error -> crash (same concept, different wording and tokenisation)
    syn_prompt = BASE_PROMPT.replace("runtime_error", "crash")
    C["synonym"] = (syn_prompt, BASE_PREFIX,
                    ["passed", "compile_error", "crash", "wrong_answer", "timeout"], 2, 3)
    # 3) answer template: drop the JSON and use a plain-text prefix
    tmpl_prompt = BASE_PROMPT + (
        "\n\nState only the single outcome word after the tag below.")
    C["template"] = (tmpl_prompt, "\nOutcome: ", BASE_LABELS, 2, 3)
    return C


def label_first_ids(tok, tail, ans_prefix, labels):
    # Same convention as extract_positions.label_first_token_ids: take the first divergent position of base and full,
    # not full[len(base)] (which overruns when the label's first token merges with the prefix's last token).
    base = tok(tail + ans_prefix, add_special_tokens=False).input_ids
    out = []
    for lab in labels:
        full = tok(tail + ans_prefix + lab, add_special_tokens=False).input_ids
        i = 0
        while i < len(base) and i < len(full) and base[i] == full[i]:
            i += 1
        if i >= len(full):  # fallback: full is a prefix of base (very rare), so tokenise the label on its own
            out.append(tok(lab, add_special_tokens=False).input_ids[0])
        else:
            out.append(full[i])
    return out


@torch.inference_mode()
def read_label_logits(model, tok, texts, lab_ids, batch_size, token_budget, max_len):
    N = len(texts)
    out = np.full((N, len(lab_ids)), np.nan, dtype=np.float32)
    lab_idx = torch.tensor(lab_ids)
    head = model.get_output_embeddings()
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    dev = next(model.parameters()).device
    for bi, idxs in enumerate(make_batches(lengths, batch_size, token_budget)):
        enc = tok([texts[i] for i in idxs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len, add_special_tokens=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        o = model(**enc)
        h = o.logits[:, -1] if hasattr(o, "logits") else head(o.hidden_states[-1][:, -1])
        lg = h.float().cpu()
        for bj, i in enumerate(idxs):
            out[i] = lg[bj, lab_idx].numpy()
        del o
    return out


def re_f1(y_true_re, pred_re):
    tp = sum(a and b for a, b in zip(y_true_re, pred_re))
    fp = sum((not a) and b for a, b in zip(y_true_re, pred_re))
    fn = sum(a and (not b) for a, b in zip(y_true_re, pred_re))
    if tp == 0:
        return 0.0
    p = tp / (tp + fp); r = tp / (tp + fn)
    return 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", default=["lcb", "codeforces"])
    ap.add_argument("--conditions", nargs="+",
                    default=["base", "labelperm", "synonym", "template"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--device-map", default=None)
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    CONDS = make_conditions()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for model_id in a.models:
        mt = model_id.replace("/", "_")
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tok.padding_side = "left"; tok.truncation_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
            device_map=dm).eval()

        for d in a.data:
            rec_path = os.path.join(os.path.dirname(__file__), "results", "records",
                                    f"{mt}__{d}.records.jsonl")
            if not os.path.exists(rec_path):
                print(f"[skip] {mt}__{d}: no records", flush=True); continue
            recs = load_records(rec_path)
            seen, R = set(), []
            for r in recs:
                if r["problem_id"] in seen or r.get("truncated"):
                    continue
                if not (r.get("code") and (r.get("code_len") or 0) > 0):
                    continue
                seen.add(r["problem_id"]); R.append(r)
            y = [r["true_label"] == "runtime_error" for r in R]
            print(f"=== {mt}__{d}: {len(R)} problems ===", flush=True)

            for cond in a.conditions:
                prompt_t, prefix, labels, re_i, wa_i = CONDS[cond]

                def user(problem, code):
                    return prompt_t.format(problem=problem, code=code)
                with_code = [PR.build_chat(tok, user(r["problem"], r["code"])) + prefix
                             for r in R]
                masked = [PR.build_chat(tok, user(r["problem"], PLACEHOLDER)) + prefix
                          for r in R]
                lab_ids = label_first_ids(tok, with_code[0][:-len(prefix)][-300:],
                                          prefix, labels)
                S = read_label_logits(model, tok, with_code, lab_ids,
                                      a.batch_size, a.token_budget, a.max_len)
                PF = read_label_logits(model, tok, masked, lab_ids,
                                       a.batch_size, a.token_budget, a.max_len)
                ok = [i for i in range(len(R))
                      if not np.isnan(S[i]).any() and not np.isnan(PF[i]).any()]
                Sk = S[ok]; PFk = PF[ok]; yk = [y[i] for i in ok]
                raw = list(Sk.argmax(1) == re_i)
                cf = list((Sk - PFk).argmax(1) == re_i)
                const = PFk.mean(0)
                res = {"tag": f"{mt}__{d}", "condition": cond, "n": len(ok),
                       "labels": labels, "re_idx": re_i,
                       "raw_re_f1": re_f1(yk, raw),
                       "cf_re_f1": re_f1(yk, cf),
                       "offset_const": [float(v) for v in const],
                       "re_minus_wa_const": float(const[re_i] - const[wa_i])}
                out = os.path.join(OUT_DIR, f"{mt}__{d}.{cond}.json")
                json.dump(res, open(out, "w"), indent=2)
                print(f"  [{cond}] raw={res['raw_re_f1']:.3f} cf={res['cf_re_f1']:.3f} "
                      f"RE-WA const={res['re_minus_wa_const']:+.2f}  n={len(ok)}",
                      flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("=== r3 perturb done ===", flush=True)


if __name__ == "__main__":
    main()
