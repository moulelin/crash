"""
Phase-2 priority 3: separating the content-free prior (the correct form of Law 1).

The offset vector is a model constant plus task and problem modulation. The separation follows the contextual-calibration tradition:
for each problem, build a hidden-code prompt (prompts.build_problem_only_prompt, code replaced by a placeholder) and,
under the same forced answer prefix, read the 5 label first-token logits as that problem's content-free prior.

Artifacts and tests:
  {mt}__{data}.pofree.jsonl              the 5-dimensional prior vector per problem
  results/positions/{tag}.pofree.json    three unlock comparisons:
    raw argmax                           the baseline (locked)
    global centering (GroupKFold out of fold)  the existing approach (a transformation variant with a mild distribution dependence)
    per-problem content-free             say - pofree[problem], zero leakage, zero training, two black-box calls
  plus the offset decomposition into a model constant (the mean over problems) and problem modulation (the standard deviation across problems).

Usage (inside the GPU container):
  python3 extract_pofree.py --models Qwen/Qwen3-0.6B Qwen/Qwen3-8B --data lcb codeforces
  python3 extract_pofree.py --models Qwen/Qwen3-32B --data lcb codeforces --device-map auto
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                                        # noqa: E402
from extract_hidden import make_batches, load_records       # noqa: E402
from extract_positions import label_first_token_ids, ANS_PREFIX  # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "positions")
LAB = PR.LABELS
RE = LAB.index("runtime_error")


@torch.inference_mode()
def pofree_logits(model, tok, texts, lab_ids, batch_size, token_budget, max_len):
    N = len(texts)
    out = np.full((N, len(LAB)), np.nan, dtype=np.float32)
    lab_idx = torch.tensor([lab_ids[l] for l in LAB])
    head = model.get_output_embeddings()
    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    batches = make_batches(lengths, batch_size, token_budget)
    dev = next(model.parameters()).device
    for bi, idxs in enumerate(batches):
        enc = tok([texts[i] for i in idxs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len, add_special_tokens=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        o = model(**enc, output_hidden_states=True)
        h = o.hidden_states[-1][:, -1]              # last position of the last layer (left padding)
        lg = head(h).float().cpu()
        for bj, i in enumerate(idxs):
            out[i] = lg[bj, lab_idx].numpy()
        del o
        if (bi + 1) % 20 == 0:
            print(f"    batch {bi+1}/{len(batches)}", flush=True)
    return out


def group_folds(groups, k=5, seed=0):
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    g2f = {g: i % k for i, g in enumerate(ug)}
    return np.array([g2f[g] for g in groups])


def re_f1(y, pred_re):
    tp = sum(a and b for a, b in zip(y, pred_re))
    fp = sum((not a) and b for a, b in zip(y, pred_re))
    fn = sum(a and (not b) for a, b in zip(y, pred_re))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--data", nargs="+", default=["lcb", "codeforces"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=32768)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--device-map", default=None)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    for model_id in a.models:
        mt = model_id.replace("/", "_")
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tok.padding_side = "left"; tok.truncation_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True,
            device_map=_dm).eval()

        for d in a.data:
            tag = f"{mt}__{mt}__{d}"
            rec_path = os.path.join(os.path.dirname(__file__), "results", "records",
                                    f"{mt}__{d}.records.jsonl")
            if not (os.path.exists(rec_path)
                    and os.path.exists(f"{POSDIR}/{tag}.saylogits.f32.npy")):
                print(f"[skip] {tag}: missing records or saylogits")
                continue
            recs = load_records(rec_path)
            seen, pids, texts = set(), [], []
            for r in recs:
                if r["problem_id"] in seen:
                    continue
                seen.add(r["problem_id"])
                pids.append(r["problem_id"])
                texts.append(PR.build_problem_only_prompt(tok, r["problem"]) + ANS_PREFIX)
            lab_ids = label_first_token_ids(tok, texts[0][:-len(ANS_PREFIX)][-200:])
            print(f"{tag}: content-free forward pass over {len(pids)} problems")
            PF = pofree_logits(model, tok, texts, lab_ids,
                               a.batch_size, a.token_budget, a.max_len)
            with open(f"{POSDIR}/{tag}.pofree.jsonl", "w", encoding="utf-8") as f:
                for pid, v in zip(pids, PF):
                    f.write(json.dumps({"problem_id": pid,
                                        "logits": [float(x) for x in v]}) + "\n")

            # ---- three unlock comparisons plus the offset decomposition ----
            say = np.load(f"{POSDIR}/{tag}.saylogits.f32.npy")[:, 0, :]
            meta = [json.loads(l) for l in
                    open(f"{POSDIR}/{tag}.positions.meta.jsonl")]
            pf_map = {pid: v for pid, v in zip(pids, PF)}
            keep = [i for i, m in enumerate(meta)
                    if not m.get("truncated") and (m.get("code_len") or 0) > 0
                    and not np.isnan(say[i]).any()
                    and m["problem_id"] in pf_map
                    and not np.isnan(pf_map[m["problem_id"]]).any()]
            S = say[keep]
            M = [meta[i] for i in keep]
            y = [m["true_label"] == "runtime_error" for m in M]
            g = [m["group"] for m in M]
            n = len(keep)

            raw = [int(s.argmax()) == RE for s in S]
            fold = group_folds(g, a.folds)
            glob = np.zeros(n, dtype=bool)
            for fno in range(a.folds):
                mu = S[fold != fno].mean(0, keepdims=True)
                te = np.where(fold == fno)[0]
                glob[te] = (S[te] - mu).argmax(1) == RE
            PFm = np.stack([pf_map[m["problem_id"]] for m in M])
            cf = (S - PFm).argmax(1) == RE

            const = PFm.mean(0)
            mod_sd = PFm.std(0)
            res = {"tag": tag, "n": n, "n_problems": len(pids),
                   "unlock_f1": {"raw": re_f1(y, raw),
                                 "global_centering": re_f1(y, list(glob)),
                                 "content_free_per_problem": re_f1(y, list(cf))},
                   "offset_const": [float(v) for v in const],
                   "offset_problem_sd": [float(v) for v in mod_sd],
                   "labels": LAB}
            out = os.path.join(OUT_DIR, f"{tag}.pofree.json")
            json.dump(res, open(out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            u = res["unlock_f1"]
            print(f"  RE-F1: raw={u['raw']:.3f} global={u['global_centering']:.3f} "
                  f"content-free={u['content_free_per_problem']:.3f}")
            print(f"  offset constants={[round(v,1) for v in const]} "
                  f"across-problem SD={[round(v,2) for v in mod_sd]} -> {out}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
