"""
Position-resolved hidden-state extraction.

extract_hidden.py only takes 3 poolings (last/codemean/promptmean). This script reads hidden states
point by point along the anatomical positions of the diagnostic prompt and plots the survival curve of
the crash signal, answering where the signal appears and where it dies.

Diagnostic prompt structure (prompts.build_diag_prompt): instructions ... [Problem] {problem}
[Your solution] ```python {code} ``` <template tail> <assistant header>.
The model then answers in guided JSON: {"reasoning": ..., "prediction": ..., "confidence": ...}.

The 9 anatomical positions (the P axis):
  0 problem_end   last token of the problem statement   <- difficulty floor (analogous to problemonly)
  1 code_first    first token of the code block
  2 code_q1       25% into the code block
  3 code_mid      50% into the code block
  4 code_q3       75% into the code block
  5 code_last     last token of the code block         <- the end of the answer
  6 post_code     code_last + 2 (closing fence)        <- the cache-position analogy in the paper
  7 prompt_last   last token of the diagnostic prompt  <- the last pool of extract_hidden, should reproduce its F1
  8 ans_pre_label last token of the forced answer prefix <- the model's next token is the label itself

Position 8 uses teacher forcing: the prompt is followed by the fixed prefix '{"reasoning": "", "prediction": "'.
Causal attention guarantees that the hidden states at positions 0 to 7 are identical to a prompt-only
forward pass, so all 9 positions come from a single pass.
At position 8 we also record the logits of the 5 label first tokens (what the mouth is about to say), which
together with the probe at the same position (what the mind knows) forms a same-position say-know comparison.

Optional rr variant: the prefix is filled with the reasoning recorded in records (truncated), testing whether
the model's own reasoning text preserves or erases the crash signal. Samples with empty reasoning are skipped.

Outputs ({tag} defaults to model__recordsname):
  {tag}.positions.f16.npy   [N, 9, L, d]
  {tag}.posvalid.npy        [N, 9]  bool, whether the position is valid (False when truncated or no code block)
  {tag}.saylogits.f32.npy   [N, 2, 5]  label first-token logits at position 8 (0=empty reasoning, 1=recorded reasoning; NaN when invalid)
  {tag}.positions.meta.jsonl / {tag}.positions.info.json

Usage:
  python extract_positions.py --model Qwen/Qwen3-0.6B \
      --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                      # noqa: E402
from extract_hidden import make_batches, load_records  # noqa: E402

DEFAULT_OUT = os.path.expandvars("${SCRATCH_ROOT}/positions")
POSITIONS = ["problem_end", "code_first", "code_q1", "code_mid", "code_q3",
             "code_last", "post_code", "prompt_last", "ans_pre_label"]
ANS_PREFIX = '{"reasoning": "", "prediction": "'
RR_MAXCHARS = 1500   # truncation length of the recorded reasoning (longer only wastes memory)

META_KEYS = ["sample_id", "problem_id", "source", "group", "rating", "k_index",
             "code_len", "finish_reason", "truncated", "avg_logprob",
             "true_label", "predicted_label", "confidence"]


def rr_prefix(reasoning):
    """Answer prefix of the recorded-reasoning variant (json.dumps handles the escaping)."""
    r = (reasoning or "")[:RR_MAXCHARS]
    return '{"reasoning": ' + json.dumps(r) + ', "prediction": "'


def label_first_token_ids(tok, prompt_tail):
    """First token id of each of the 5 labels in the answer-prefix context, i.e. any prompt tail plus ANS_PREFIX."""
    base = tok(prompt_tail + ANS_PREFIX, add_special_tokens=False).input_ids
    ids = {}
    for lab in PR.LABELS:
        full = tok(prompt_tail + ANS_PREFIX + lab, add_special_tokens=False).input_ids
        # the first position differing from base is the label's first token (the BPE boundary after '"' usually lines up exactly)
        i = 0
        while i < len(base) and i < len(full) and base[i] == full[i]:
            i += 1
        ids[lab] = full[i]
    if len(set(ids.values())) < len(ids):
        print(f"[warn] label first tokens collide: {ids}")
    return ids


def find_token(offsets, attn, char_idx):
    """Index of the token containing char_idx, or None under left padding or truncation. offsets is [T,2] on cpu."""
    m = ((offsets[:, 0] <= char_idx) & (offsets[:, 1] > char_idx) &
         (offsets[:, 1] > offsets[:, 0]) & (attn > 0))
    nz = m.nonzero()
    return int(nz[0]) if len(nz) else None


@torch.inference_mode()
def forward_positions(model, tok, texts, anchors, sel_layers, lab_ids, a,
                      gather_saylogits=True, only_last=False):
    """Batched forward pass, reading hidden states at each sample's anchors (a dict of character anchors).
    With only_last=True it reads the last token of the sequence only (used by the rr variant) and returns [N, L, d].
    Otherwise it returns (X [N,9,L,d], valid [N,9], say [N,5])."""
    N = len(texts)
    d = getattr(model.config, "hidden_size", None) or \
        model.config.text_config.hidden_size
    L = len(sel_layers)
    P = len(POSITIONS)
    if only_last:
        X = np.full((N, L, d), np.nan, dtype=np.float16)
    else:
        X = np.full((N, P, L, d), np.nan, dtype=np.float16)
        valid = np.zeros((N, P), dtype=bool)
    say = np.full((N, len(PR.LABELS)), np.nan, dtype=np.float32)
    lab_idx = torch.tensor([lab_ids[l] for l in PR.LABELS])
    head = model.get_output_embeddings()

    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    batches = make_batches(lengths, a.batch_size, a.token_budget)
    dev = next(model.parameters()).device

    for bi, idxs in enumerate(batches):
        btexts = [texts[i] for i in idxs]
        enc = tok(btexts, return_tensors="pt", padding=True,
                  truncation=True, max_length=a.max_len,
                  return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.pop("offset_mapping")            # [B,T,2] character spans in the original text
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        attn = enc["attention_mask"].cpu()             # [B,T]
        T = attn.shape[1]

        for bj, i in enumerate(idxs):
            om, am = offsets[bj], attn[bj]
            last_tok = T - 1                           # left padding, so the last position is always valid
            if only_last:
                X[i] = torch.stack([hs[l][bj, last_tok] for l in sel_layers]) \
                    .float().cpu().numpy()
                if gather_saylogits:
                    lg = head(hs[len(hs) - 1][bj, last_tok]).float().cpu()
                    say[i] = lg[lab_idx].numpy()
                continue
            # character anchors -> token indices
            tix = [None] * P
            anch = anchors[i]
            for p, key in enumerate(POSITIONS):
                if key == "ans_pre_label":
                    tix[p] = last_tok
                elif key == "post_code":
                    base = find_token(om, am, anch.get("code_last", -1)) \
                        if anch.get("code_last") is not None else None
                    tix[p] = min(base + 2, last_tok) if base is not None else None
                else:
                    c = anch.get(key)
                    tix[p] = find_token(om, am, c) if c is not None else None
            for p in range(P):
                if tix[p] is None:
                    continue
                valid[i, p] = True
                X[i, p] = torch.stack([hs[l][bj, tix[p]] for l in sel_layers]) \
                    .float().cpu().numpy()
            if gather_saylogits:
                lg = head(hs[len(hs) - 1][bj, last_tok]).float().cpu()
                say[i] = lg[lab_idx].numpy()
        del out, hs
        if (bi + 1) % 20 == 0:
            print(f"  batch {bi+1}/{len(batches)}", flush=True)
    if only_last:
        return X, say
    return X, valid, say


def build_anchor(prompt, problem, code):
    """Character anchors for each anatomical position (a missing key is None and marked invalid at forward time)."""
    a = {}
    pp = prompt.find(problem) if problem else -1
    a["problem_end"] = pp + len(problem) - 1 if pp >= 0 else None
    cs = prompt.find(code) if code else -1
    if cs >= 0:
        ce = cs + len(code)
        a["code_first"] = cs
        a["code_q1"] = cs + int(0.25 * len(code))
        a["code_mid"] = cs + int(0.50 * len(code))
        a["code_q3"] = cs + int(0.75 * len(code))
        a["code_last"] = ce - 1
    else:
        for k in ["code_first", "code_q1", "code_mid", "code_q3", "code_last"]:
            a[k] = None
    a["prompt_last"] = len(prompt) - 1
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--tag", default=None)
    p.add_argument("--layer-stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--max-len", type=int, default=16384)
    p.add_argument("--device-map", default=None)
    p.add_argument("--skip-rr", action="store_true",
                   help="skip the recorded-reasoning variant")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=_dm)
    model.eval()

    _cfg = model.config
    n_total = getattr(_cfg, "num_hidden_layers", None) or \
        _cfg.text_config.num_hidden_layers
    sel_layers = sorted(set(range(0, n_total + 1, a.layer_stride)) | {n_total})
    _ctx = getattr(_cfg, "max_position_embeddings", None)
    if _ctx and a.max_len > int(_ctx):
        print(f"[ctx] max_len {a.max_len}->{int(_ctx)}")
        a.max_len = int(_ctx)
    print(f"model {a.model}: {n_total} layers, extracting {len(sel_layers)}")

    recs = load_records(a.records)
    rec_stem = os.path.basename(a.records).replace(".records.jsonl", "")
    tag = a.tag or f"{a.model.replace('/', '_')}__{rec_stem}"

    texts, anchors = [], []
    for r in recs:
        prompt = PR.build_diag_prompt(tok, r["problem"], r["code"])
        texts.append(prompt + ANS_PREFIX)
        anchors.append(build_anchor(prompt, r["problem"], r["code"]))
    lab_ids = label_first_token_ids(tok, texts[0][:-len(ANS_PREFIX)][-200:])
    print(f"label first tokens: { {k: tok.decode([v]) for k, v in lab_ids.items()} }")

    # anatomical position sanity check: print the decoded token at each anchor of the first sample
    enc0 = tok(texts[0], return_tensors="pt", return_offsets_mapping=True,
               add_special_tokens=False, truncation=True, max_length=a.max_len)
    om0, am0 = enc0["offset_mapping"][0], enc0["attention_mask"][0]
    for key in POSITIONS:
        if key == "ans_pre_label":
            ti = am0.shape[0] - 1
        elif key == "post_code":
            b = find_token(om0, am0, anchors[0].get("code_last", -1))
            ti = min(b + 2, am0.shape[0] - 1) if b is not None else None
        else:
            c = anchors[0].get(key)
            ti = find_token(om0, am0, c) if c is not None else None
        txt = tok.decode(enc0["input_ids"][0][ti]) if ti is not None else "(invalid)"
        print(f"  [sanity] {key:<14} tok={ti} {txt!r}")

    X, valid, say0 = forward_positions(model, tok, texts, anchors,
                                       sel_layers, lab_ids, a)

    # rr variant: one extra forward pass over samples with non-empty reasoning, reading the last token only
    say1 = np.full_like(say0, np.nan)
    Xrr = None
    rr_idx = [i for i, r in enumerate(recs) if (r.get("reasoning") or "").strip()]
    if not a.skip_rr and rr_idx:
        print(f"rr variant: {len(rr_idx)}/{len(recs)} samples have non-empty reasoning")
        rr_texts = [PR.build_diag_prompt(tok, recs[i]["problem"], recs[i]["code"])
                    + rr_prefix(recs[i]["reasoning"]) for i in rr_idx]
        Xr, sayr = forward_positions(model, tok, rr_texts,
                                     [None] * len(rr_texts), sel_layers,
                                     lab_ids, a, only_last=True)
        Xrr = np.full((len(recs),) + Xr.shape[1:], np.nan, dtype=np.float16)
        for j, i in enumerate(rr_idx):
            Xrr[i] = Xr[j]
            say1[i] = sayr[j]
    else:
        print("rr variant: skipped (all reasoning empty, or --skip-rr)")

    np.save(os.path.join(a.out_dir, f"{tag}.positions.f16.npy"), X)
    np.save(os.path.join(a.out_dir, f"{tag}.posvalid.npy"), valid)
    np.save(os.path.join(a.out_dir, f"{tag}.saylogits.f32.npy"),
            np.stack([say0, say1], axis=1))
    if Xrr is not None:
        np.save(os.path.join(a.out_dir, f"{tag}.ans_rr.f16.npy"), Xrr)
    with open(os.path.join(a.out_dir, f"{tag}.positions.meta.jsonl"),
              "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps({k: r.get(k) for k in META_KEYS},
                               ensure_ascii=False) + "\n")
    with open(os.path.join(a.out_dir, f"{tag}.positions.info.json"),
              "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "records": a.records,
                   "positions": POSITIONS, "layers": sel_layers,
                   "labels": PR.LABELS,
                   "label_token": {k: int(v) for k, v in lab_ids.items()},
                   "ans_prefix": ANS_PREFIX, "n_rr": len(rr_idx),
                   "valid_per_pos": {POSITIONS[p]: int(valid[:, p].sum())
                                     for p in range(len(POSITIONS))},
                   "max_len": a.max_len}, f, indent=2, ensure_ascii=False)
    print(f"done: {tag} -> {a.out_dir}")
    print("  valid samples per position:", {POSITIONS[p]: int(valid[:, p].sum())
                          for p in range(len(POSITIONS))})


if __name__ == "__main__":
    main()
