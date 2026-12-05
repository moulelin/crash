"""
Phase-2 priority 2 (first stage): feasibility of gating at generation time, the detection curve of knowing it will crash halfway through writing.

E1 dissects positions in the diagnostic context (re-reading); this script switches to the generation context, using the gen prompt plus a
teacher-forced code prefix and reading hidden states at 25/50/75/100% of the way through the code. It is a single forward pass, and
causal attention guarantees the hidden state at each prefix position matches real generation exactly (the code was produced by the same model).

Two questions are answered:
  1. early detectability: the AUC curve of the crash signal at code completion fraction f (f=0.25..1.0).
  2. context comparison: at the same code and the same depth, which is stronger, the generation context or the diagnostic context (E1's code_q*),
     which is the difference between knowing while writing and only knowing on re-reading.

Artifacts: {tag}.genctx.f16.npy [N,4,L,d] plus meta and the probe results JSON (per depth and per layer).
Simulating the gating policy (the token-budget curve of abort-and-resample) is the next offline step.

Usage (inside the GPU container): python3 extract_genctx.py --model Qwen/Qwen3-8B --data lcb
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                                   # noqa: E402
import train_probes as TP                              # noqa: E402
from extract_hidden import make_batches, load_records  # noqa: E402
from extract_positions import find_token               # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "positions")
FRACS = [0.25, 0.5, 0.75, 1.0]


@torch.inference_mode()
def forward_genctx(model, tok, texts, anchors, sel_layers, a):
    N = len(texts)
    d = getattr(model.config, "hidden_size", None) or \
        model.config.text_config.hidden_size
    L, F = len(sel_layers), len(FRACS)
    X = np.full((N, F, L, d), np.nan, dtype=np.float16)
    valid = np.zeros((N, F), dtype=bool)
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    batches = make_batches(lengths, a.batch_size, a.token_budget)
    dev = next(model.parameters()).device
    for bi, idxs in enumerate(batches):
        enc = tok([texts[i] for i in idxs], return_tensors="pt", padding=True,
                  truncation=True, max_length=a.max_len,
                  return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.pop("offset_mapping")
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        attn = enc["attention_mask"].cpu()
        for bj, i in enumerate(idxs):
            om, am = offsets[bj], attn[bj]
            for fi, c in enumerate(anchors[i]):
                ti = find_token(om, am, c) if c is not None else None
                if ti is None:
                    continue
                valid[i, fi] = True
                X[i, fi] = torch.stack([hs[l][bj, ti] for l in sel_layers]) \
                    .float().cpu().numpy()
        del out, hs
        if (bi + 1) % 20 == 0:
            print(f"  batch {bi+1}/{len(batches)}", flush=True)
    return X, valid


def binary_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="lcb", choices=["lcb", "codeforces"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--max-len", type=int, default=10240)
    p.add_argument("--layer-stride", type=int, default=1)
    p.add_argument("--device-map", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--backend", default="torch")
    a = p.parse_args()
    TP._BACKEND["name"] = a.backend
    os.makedirs(OUT_DIR, exist_ok=True)

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"
    recs = load_records(os.path.join(os.path.dirname(__file__), "results", "records",
                                     f"{mt}__{a.data}.records.jsonl"))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"; tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=_dm).eval()
    n_total = getattr(model.config, "num_hidden_layers", None) or \
        model.config.text_config.num_hidden_layers
    sel_layers = sorted(set(range(0, n_total + 1, a.layer_stride)) | {n_total})

    # generation context: the gen prompt (as it was when this code was produced) plus the start of the code block and the full code
    # (a single forward pass, reading at the character anchors for 25/50/75/100%)
    texts, anchors = [], []
    for r in recs:
        gp = PR.build_chat(tok, PR.GEN_PROMPT.format(problem=r["problem"]))
        body = gp + "```python\n" + r["code"]
        cs = len(gp) + len("```python\n")
        anc = [cs + max(0, int(f * len(r["code"])) - 1) if r["code"] else None
               for f in FRACS]
        texts.append(body)
        anchors.append(anc)

    X, valid = forward_genctx(model, tok, texts, anchors, sel_layers, a)
    np.save(f"{POSDIR}/{tag}.genctx.f16.npy", X)
    np.save(f"{POSDIR}/{tag}.genctx_valid.npy", valid)
    print("valid per depth:", {f: int(valid[:, i].sum()) for i, f in enumerate(FRACS)})

    del model
    torch.cuda.empty_cache()

    # ---- per-depth probing and comparison with the diagnostic context ----
    meta = TP.load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    assert len(meta) == len(recs)
    keep = [i for i, m in enumerate(meta)
            if not m.get("truncated") and (m.get("code_len") or 0) > 0
            and valid[i].all()]
    Xk = X[keep].astype(np.float32)
    y = ["re" if meta[i]["true_label"] == "runtime_error" else "other" for i in keep]
    yb = [v == "re" for v in y]
    groups = [meta[i]["group"] for i in keep]
    pids = [meta[i]["problem_id"] for i in keep]
    print(f"probing {len(keep)} samples")

    from collections import defaultdict
    def within_auc(score):
        by = defaultdict(list)
        for j, pid in enumerate(pids):
            by[pid].append(j)
        aucs = []
        for js in by.values():
            ys = [yb[j] for j in js]
            if len(set(ys)) < 2:
                continue
            aa = binary_auc(ys, [score[j] for j in js])
            if aa is not None:
                aucs.append(aa)
        return float(np.mean(aucs)) if aucs else None

    result = {"tag": tag, "n": len(keep), "fracs": FRACS, "layers": sel_layers,
              "depth": []}
    for fi, f in enumerate(FRACS):
        per_layer, best, (bpred, bproba, bcls) = TP.layer_sweep(
            Xk[:, fi], y, groups, a.folds)
        p_re = bproba[:, bcls.index("re")]
        row = {"frac": f, "best_layer": sel_layers[best],
               "pooled_auc": binary_auc(yb, p_re),
               "within_auc": within_auc(p_re),
               "grid_macro_f1": [m["macro_f1"] for m in per_layer]}
        result["depth"].append(row)
        print(f"  completion {f:.0%}: bestL={sel_layers[best]} "
              f"pooled AUC={row['pooled_auc']:.3f} within={row['within_auc']}")

    out = os.path.join(OUT_DIR, f"{tag}.genctx.probe.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
