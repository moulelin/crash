"""Regenerate only the problem-only ("difficulty floor") states.

The self-code cells kept {tag}.last.f16.npy but their {tag}.problemonly.f16.npy
were deleted, so the floor control cannot be scored on crash AUROC.  Re-running
extract_hidden.py would redo the expensive per-sample diagnostic forward pass;
this script does the cheap half only, one short forward per distinct problem.

The selected layer list is read back from the existing {tag}.info.json rather
than recomputed, so the new tensor indexes layers exactly like the stored
per-sample tensor and the nested fold layers stay meaningful.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as PR  # noqa: E402
from extract_hidden import forward_extract, load_records  # noqa: E402

OUT_DIR = os.path.expandvars("${SCRATCH_ROOT}/hidden")


def run(model_id, bench, model, tok, a):
    mt = model_id.replace("/", "_")
    tag = f"{mt}__{mt}__{bench}"
    out_npy = os.path.join(a.out_dir, f"{tag}.problemonly.f16.npy")
    if os.path.exists(out_npy) and not a.overwrite:
        print(f"[skip] {tag}: already present")
        return

    info_path = os.path.join(a.out_dir, f"{tag}.info.json")
    if not os.path.exists(info_path):
        info_path = os.path.join(a.out_dir, f"{mt}__{mt}__bigcodebench.info.json")
    sel_layers = json.load(open(info_path))["layers"]

    rec_path = os.path.join(a.record_dir, f"{mt}__{bench}.records.jsonl")
    recs = load_records(rec_path)
    seen, pids, texts = set(), [], []
    for r in recs:
        if r["problem_id"] in seen:
            continue
        seen.add(r["problem_id"])
        pids.append(r["problem_id"])
        texts.append(PR.build_problem_only_prompt(tok, r["problem"]))

    print(f"{tag}: {len(pids)} problems, {len(sel_layers)} layers", flush=True)
    plast, _, _, _ = forward_extract(model, tok, texts,
                                     [None] * len(texts), sel_layers, a)
    np.save(out_npy, plast)
    with open(os.path.join(a.out_dir, f"{tag}.problemonly.meta.jsonl"),
              "w", encoding="utf-8") as f:
        for pid in pids:
            f.write(json.dumps({"problem_id": pid}) + "\n")
    print(f"DONE {tag} -> {plast.shape}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", nargs="+", default=["lcb", "codeforces", "bigcodebench"])
    p.add_argument("--record-dir", default="results/records")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--max-len", type=int, default=16384)
    p.add_argument("--device-map", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=dm).eval()

    ctx = getattr(model.config, "max_position_embeddings", None)
    if ctx and a.max_len > int(ctx):
        print(f"[ctx] {a.model}: max_len {a.max_len}->{int(ctx)}")
        a.max_len = int(ctx)

    for bench in a.data:
        try:
            run(a.model, bench, model, tok, a)
        except Exception as e:
            print(f"FAIL {a.model}/{bench}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
