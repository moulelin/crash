"""
Stage 2 (GPU, HF transformers): rebuild, for every record, exactly the diagnostic prompt gen_diag used,
run a forward pass without generating (output_hidden_states=True), and store the hidden states.

Each (model, records) pair produces (stored on scratch in fp16 by default):
  {tag}.last.f16.npy        [N, n_layers, d]  last prompt token, the moment the model is about to speak
  {tag}.codemean.f16.npy    [N, n_layers, d]  mean pooling over code-block tokens (robustness control)
  {tag}.promptmean.f16.npy  [N, n_layers, d]  mean pooling over the whole prompt (robustness control)
  {tag}.problemonly.f16.npy [P, n_layers, d]  problem-statement-only difficulty floor prompt (the cheap version of control 1)
  {tag}.meta.jsonl          N rows aligned with the npy rows (sample_id, labels, group and other light fields)
  {tag}.problemonly.meta.jsonl
  {tag}.info.json           layer index list, hidden size, model id

Cross-model probing is supported for free: --model A with --records of B means A reads B's code.

Usage:
  python extract_hidden.py --model Qwen/Qwen3-8B \
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl
  # 32B over 2 cards: --device-map auto --batch-size 2 --layer-stride 2
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR  # noqa: E402

DEFAULT_OUT = os.path.expandvars("${SCRATCH_ROOT}/hidden")

META_KEYS = ["sample_id", "problem_id", "source", "group", "rating", "k_index",
             "code_len", "finish_reason", "truncated", "avg_logprob",
             "true_label", "predicted_label", "confidence"]


def load_records(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    print(f"loaded {len(recs)} records: {path}")
    return recs


def make_batches(lengths, max_bs, token_budget):
    """Batch by sorted length (short sequences in large batches, long ones in small batches) and return batches of original indices."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        cur.append(i)
        if len(cur) >= max_bs or lengths[i] * len(cur) >= token_budget:
            batches.append(cur); cur = []
    if cur:
        batches.append(cur)
    return batches


@torch.inference_mode()
def forward_extract(model, tok, texts, code_spans, sel_layers, a):
    """Batched forward pass over texts, returning (last, codemean, promptmean, mask_empty).
    All three positional poolings are [N, L, d] and come from the same forward pass (robustness controls):
      last       last prompt token, the moment the model is about to speak (main experiment)
      codemean   mean over code-block tokens
      promptmean mean over all prompt tokens
    code_spans[i] is (char_start, char_end), or None when there is no code block to pool."""
    N = len(texts)
    d = getattr(model.config, "hidden_size", None) or \
        model.config.text_config.hidden_size   # multimodal checkpoints (Gemma-3) keep it in text_config
    L = len(sel_layers)
    last = np.zeros((N, L, d), dtype=np.float16)
    cmean = np.zeros((N, L, d), dtype=np.float16)
    pmean = np.zeros((N, L, d), dtype=np.float16)
    mask_empty = np.zeros(N, dtype=bool)

    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    batches = make_batches(lengths, a.batch_size, a.token_budget)
    dev = next(model.parameters()).device

    for bi, idxs in enumerate(batches):
        btexts = [texts[i] for i in idxs]
        enc = tok(btexts, return_tensors="pt", padding=True,
                  truncation=True, max_length=a.max_len,
                  return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.pop("offset_mapping")          # [B, T, 2] character spans in the original text
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states                       # tuple(L_total+1) of [B, T, d]
        attn = enc["attention_mask"]                 # [B, T], left padding is 0
        B = attn.shape[0]

        # precompute each sample's prompt and code-block weights (shared across layers, computed once)
        pw = attn.to(hs[0].dtype)                     # [B, T] whole-prompt pooling weights
        cw = torch.zeros_like(pw)                     # [B, T] code-block pooling weights
        has_code = np.zeros(B, dtype=bool)
        for bj, i in enumerate(idxs):
            span = code_spans[i]
            if span is None:
                continue
            cs, ce = span
            om = offsets[bj]
            m = ((om[:, 0] >= cs) & (om[:, 1] <= ce) &
                 (om[:, 1] > om[:, 0]) & (attn[bj].cpu() > 0))
            if m.any():
                cw[bj] = m.to(cw.dtype).to(dev)
                has_code[bj] = True

        # process layer by layer instead of stacking 37 layers, which would hold two copies of the hidden states in VRAM and OOM.
        # Each layer is written straight into column li of the corresponding CPU numpy array.
        for li, l in enumerate(sel_layers):
            h = hs[l]                                 # [B, T, d]
            last[idxs, li, :] = h[:, -1, :].float().cpu().numpy().astype(np.float16)
            pv = (h * pw[:, :, None]).sum(1) / pw.sum(1, keepdim=True)
            pmean[idxs, li, :] = pv.float().cpu().numpy().astype(np.float16)
            denom = cw.sum(1, keepdim=True).clamp_min(1e-6)
            mv = (h * cw[:, :, None]).sum(1) / denom
            cmean[idxs, li, :] = mv.float().cpu().numpy().astype(np.float16)

        # samples with no code block: cmean falls back to the last token
        for bj, i in enumerate(idxs):
            if not has_code[bj]:
                mask_empty[i] = True
                cmean[i] = last[i]
        del out, hs
        if (bi + 1) % 20 == 0:
            print(f"  batch {bi+1}/{len(batches)}", flush=True)
    return last, cmean, pmean, mask_empty


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--tag", default=None,
                   help="output prefix; defaults to encodermodel__recordsfilename, which keeps cross-model probes apart")
    p.add_argument("--layer-stride", type=int, default=1, help="extract every n-th layer (2 is recommended for 32B)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=32768,
                   help="token cap per batch, which bounds the hidden_states memory")
    p.add_argument("--max-len", type=int, default=16384)
    p.add_argument("--device-map", default=None, help="use auto to spread 32B over 2 cards")
    p.add_argument("--skip-problem-only", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"   # truncate the head of the problem statement, preserving the last token (the moment before answering)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
            device_map=_dm)
    except ValueError:
        # Gemma-3 4B+ and other multimodal checkpoints are not in the CausalLM mapping; text-only use goes through the generic AutoModel
        # (Gemma3ForConditionalGeneration), whose hidden_states have the same meaning for text-only input.
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
            device_map=_dm)
    model.eval()

    _cfg = model.config
    # multimodal checkpoints keep the layer count in text_config
    n_total = getattr(_cfg, "num_hidden_layers", None) or \
        _cfg.text_config.num_hidden_layers        # len(hidden_states) = n_total+1
    sel_layers = sorted(set(range(0, n_total + 1, a.layer_stride)) | {n_total})
    print(f"model {a.model}: {n_total} layers, extracting {len(sel_layers)}: {sel_layers}")

    # clamp max_len to the model's real context (OLMo-2 and others have only 4096, where passing 16384 overflows the position ids and crashes).
    _model_ctx = getattr(_cfg, "max_position_embeddings", None) or \
        getattr(getattr(_cfg, "text_config", None), "max_position_embeddings", None)
    if _model_ctx and a.max_len > int(_model_ctx):
        print(f"[ctx] {a.model}: max_len {a.max_len}->{int(_model_ctx)}")
        a.max_len = int(_model_ctx)

    recs = load_records(a.records)
    rec_stem = os.path.basename(a.records).replace(".records.jsonl", "")
    tag = a.tag or f"{a.model.replace('/', '_')}__{rec_stem}"

    # ---- main forward pass: the diagnostic prompt, same builder and same string as gen_diag ----
    texts, spans = [], []
    for r in recs:
        prompt = PR.build_diag_prompt(tok, r["problem"], r["code"])
        cs = prompt.find(r["code"]) if r["code"] else -1
        texts.append(prompt)
        spans.append((cs, cs + len(r["code"])) if cs >= 0 else None)
    last, cmean, pmean, mask_empty = forward_extract(model, tok, texts, spans,
                                                     sel_layers, a)

    np.save(os.path.join(a.out_dir, f"{tag}.last.f16.npy"), last)
    np.save(os.path.join(a.out_dir, f"{tag}.codemean.f16.npy"), cmean)
    np.save(os.path.join(a.out_dir, f"{tag}.promptmean.f16.npy"), pmean)
    with open(os.path.join(a.out_dir, f"{tag}.meta.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            m = {k: r.get(k) for k in META_KEYS}
            m["code_mask_empty"] = bool(mask_empty[i])
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # ---- difficulty-floor forward pass: once per problem, with the code hidden ----
    if not a.skip_problem_only:
        seen, prob_ids, prob_texts = set(), [], []
        for r in recs:
            if r["problem_id"] in seen:
                continue
            seen.add(r["problem_id"])
            prob_ids.append(r["problem_id"])
            prob_texts.append(PR.build_problem_only_prompt(tok, r["problem"]))
        plast, _, _, _ = forward_extract(model, tok, prob_texts,
                                         [None] * len(prob_texts), sel_layers, a)
        np.save(os.path.join(a.out_dir, f"{tag}.problemonly.f16.npy"), plast)
        with open(os.path.join(a.out_dir, f"{tag}.problemonly.meta.jsonl"),
                  "w", encoding="utf-8") as f:
            for pid in prob_ids:
                f.write(json.dumps({"problem_id": pid}) + "\n")

    with open(os.path.join(a.out_dir, f"{tag}.info.json"), "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "records": a.records, "layers": sel_layers,
                   "hidden_size": model.config.hidden_size,
                   "n_code_mask_empty": int(mask_empty.sum()),
                   "max_len": a.max_len}, f, indent=2)
    print(f"done: {tag} -> {a.out_dir} (code_mask_empty={int(mask_empty.sum())})")


if __name__ == "__main__":
    main()
