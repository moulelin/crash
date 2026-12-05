"""
RQ-mechanism (act three): steering as a causal intervention.

An "RE direction" is computed from hidden states (diff of means, mean of RE samples minus mean of non-RE
samples, at a chosen layer). During verbal self-diagnosis alpha * direction is injected into that layer's
residual stream, to see whether the mouth switches from WA to RE.

Design points:
  - the direction is estimated on the fit group, and evaluation uses the held-out group only (split by meta group, no cross-group leakage)
  - random control: a random direction of the same norm, ruling out that any perturbation makes the model shout RE
  - alpha=0 is the baseline, on the same samples with the same decoding configuration, so it is strictly comparable
  - two rates are evaluated, P(say RE | true RE) as causal recall and P(say RE | true non-RE) as the false alarm (specificity)

Outputs: results/steering/{tag}.steer.json (summary plus per-sample detail) and a table on stdout

Usage (GPU node container, 8B on one card):
  python3 steer_diag.py --model Qwen/Qwen3-8B --data lcb
  python3 steer_diag.py --model Qwen/Qwen3-8B --data lcb \
      --alphas 0,1,2,4,8 --n-eval 200 --layer -1   # -1 = take best_layer from probe.json
"""
import os
import sys
import json
import argparse
import random

# compute nodes have no external network, so force HF to use the local cache and avoid 401 on gated repos (Llama and friends)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG  # noqa: E402

HIDDEN_DIR = os.path.expandvars("${SCRATCH_ROOT}/hidden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "steering")


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def resolve_layers(tag, a, n_total):
    """Decide which decoder layers to sweep (hidden_states indices, 1..n_total).
    --layers "18,24,30" sweeps those layers explicitly, otherwise the default is the mid-to-late layer round(0.6*L) (best_layer=4 was too shallow and was dropped)."""
    if a.layers:
        return [int(x) for x in a.layers.split(",")]
    if a.layer >= 1:
        return [a.layer]
    return [max(1, round(0.6 * n_total))]


def split_groups(tag, a, rng, record_labels=None):
    """Split fit/eval by group (no cross-group leakage), computed once and reused by every layer."""
    meta = load_jsonl(os.path.join(a.features_dir, f"{tag}.meta.jsonl"))
    groups = sorted({m["group"] for m in meta})
    rng.shuffle(groups)
    fit_groups = set(groups[: len(groups) // 2])
    fit_re, fit_other, eval_ids = [], [], []
    for i, m in enumerate(meta):
        if m.get("truncated"):
            continue
        label = (record_labels[m["sample_id"]] if record_labels is not None
                 else m["true_label"])
        if m["group"] in fit_groups:
            (fit_re if label == "runtime_error" else fit_other).append(i)
        else:
            eval_ids.append(i)
    assert len(fit_re) >= 20, f"too few RE samples in the fit group ({len(fit_re)}), change dataset or seed"
    return meta, fit_re, fit_other, eval_ids


def build_direction(tag, layer, fit_re, fit_other, a, rng):
    """Unit diff-of-means RE direction for one layer, a unit random control, and that layer's typical residual norm (the alpha scale).
    Key fix: the injected amount is alpha * norm_scale * unit direction, so alpha means a multiple of the residual norm.
    Otherwise the raw diff-of-means drowns in the deep-layer residual and injecting does nothing, which is why the previous run was all zeros."""
    X = np.load(os.path.join(a.features_dir, f"{tag}.{a.pool}.f16.npy")).astype(np.float32)
    info = json.load(open(os.path.join(a.features_dir, f"{tag}.info.json")))
    li = info["layers"].index(layer)

    d_re = X[fit_re, li].mean(0) - X[fit_other, li].mean(0)
    unit_re = d_re / (np.linalg.norm(d_re) + 1e-8)
    r = rng.standard_normal(d_re.shape).astype(np.float32)
    unit_rand = r / (np.linalg.norm(r) + 1e-8)
    norm_scale = float(np.median(np.linalg.norm(X[fit_re + fit_other, li], axis=1)))
    print(f"layer {layer} (idx {li}): |d_re|={np.linalg.norm(d_re):.2f}, "
          f"median residual norm={norm_scale:.1f} (the unit of alpha), "
          f"cos(re,rand)={float(unit_re @ unit_rand):+.3f}")
    return unit_re, unit_rand, norm_scale


def pick_eval(meta, eval_ids, n_eval, rng, record_labels=None):
    """Take n/2 true RE and n/2 non-RE from the held-out group (non-RE stratified by class)."""
    def label(i):
        return (record_labels[meta[i]["sample_id"]] if record_labels is not None
                else meta[i]["true_label"])

    re_pool = [i for i in eval_ids if label(i) == "runtime_error"]
    by_cls = {}
    for i in eval_ids:
        c = label(i)
        if c != "runtime_error":
            by_cls.setdefault(c, []).append(i)
    rng.shuffle(re_pool)
    n_re = min(n_eval // 2, len(re_pool))
    sel = re_pool[:n_re]
    target_other = min(n_re, sum(len(pool) for pool in by_cls.values()))
    other = []
    for pool in by_cls.values():
        rng.shuffle(pool)
    # Round-robin keeps the non-RE half stratified without dropping the
    # remainder when target_other is not divisible by the number of classes.
    while len(other) < target_other:
        added = False
        for c in sorted(by_cls):
            if by_cls[c] and len(other) < target_other:
                other.append(by_cls[c].pop())
                added = True
        if not added:
            break
    sel += other
    print(f"eval: {len(sel)} samples (RE {len([i for i in sel if label(i)=='runtime_error'])})")
    return sel


class Steer:
    """Forward hook that adds alpha * vec to the prompt-final residual of the prefill only.
    vec is a unit direction and alpha already carries norm_scale (multiplied in main).
    Under device_map=auto that layer's output may not live on vec's device, so the injection is aligned to the output's device and dtype
    (one of the previous silent failure points). With verify=True the norm change before and after injection is logged, proving the hook fired."""

    def __init__(self):
        self.vec, self.alpha = None, 0.0
        self.verify, self.last_delta, self.last_base = False, None, None

    def _add(self, h):
        # With KV caching, the prefill call has sequence length > 1 and later
        # decoding calls have length 1.  The intervention is defined on the
        # pre-answer prompt state, so never broadcast across the prompt and do
        # not repeatedly inject at generated tokens.
        if h.ndim != 3 or h.shape[1] <= 1:
            return h
        v = self.vec.to(device=h.device, dtype=h.dtype)
        if self.verify:
            self.last_base = float(h[:, -1].norm(dim=-1).mean())
            self.last_delta = float((self.alpha * v).norm())
        steered = h.clone()
        steered[:, -1, :] = steered[:, -1, :] + self.alpha * v
        return steered

    def __call__(self, module, inputs, output):
        if self.alpha == 0.0 or self.vec is None:
            return output
        if isinstance(output, tuple):
            return (self._add(output[0]),) + output[1:]
        return self._add(output)


@torch.inference_mode()
def gen_batch(model, tok, texts, a):
    outs = []
    for s in range(0, len(texts), a.batch_size):
        bt = texts[s: s + a.batch_size]
        enc = tok(bt, return_tensors="pt", padding=True,
                  truncation=True, max_length=a.max_model_len).to(model.device)
        ids = model.generate(**enc, max_new_tokens=a.max_new_tokens,
                             do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for j in range(len(bt)):
            outs.append(tok.decode(ids[j, enc["input_ids"].shape[1]:],
                                   skip_special_tokens=True))
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, choices=["lcb", "codeforces"])
    p.add_argument("--pool", default="last")
    p.add_argument("--features-dir", default=HIDDEN_DIR)
    p.add_argument("--records-dir", default=os.path.join(os.path.dirname(__file__),
                                                          "results", "records"))
    p.add_argument("--layer", type=int, default=-1,
                   help="single injection layer (1..L); with -1 and no --layers the default is the mid-to-late layer round(0.6*L)")
    p.add_argument("--layers", default="",
                   help="comma-separated multi-layer sweep, e.g. 18,24,30 (overrides --layer)")
    p.add_argument("--alphas", default="0,2,4,8,16",
                   help="the unit of alpha is a multiple of that layer's median residual norm; 0 is the baseline")
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--no-random-control", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    # take the problem statement and code from records, rebuilding exactly the diagnostic prompt gen_diag used
    rec_path = os.path.join(a.records_dir, f"{mt}__{a.data}.records.jsonl")
    recs = {r["sample_id"]: r for r in load_jsonl(rec_path)}
    record_labels = {sid: r["true_label"] for sid, r in recs.items()}
    meta, fit_re, fit_other, eval_ids = split_groups(tag, a, rng, record_labels)
    sel = pick_eval(meta, eval_ids, a.n_eval, rng, record_labels)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    model.eval()
    n_total = model.config.num_hidden_layers

    texts, items = [], []
    for i in sel:
        r = recs[meta[i]["sample_id"]]
        texts.append(PR.build_diag_prompt(tok, r["problem"], r["code"]))
        items.append({"sample_id": r["sample_id"], "true_label": r["true_label"],
                      "baseline_predicted": r.get("predicted_label")})

    def evaluate(steer, dname, alpha):
        steer.alpha = alpha
        outs = gen_batch(model, tok, texts, a)
        n_re_t, say_re_t, n_o, say_re_o, unparsed = 0, 0, 0, 0, 0
        for it, raw in zip(items, outs):
            lab = DG.parse_label(raw)
            per_sample.append({**it, "direction": dname, "alpha": alpha,
                               "steered_predicted": lab})
            if lab == "unparsed":
                unparsed += 1
            if it["true_label"] == "runtime_error":
                n_re_t += 1; say_re_t += (lab == "runtime_error")
            else:
                n_o += 1; say_re_o += (lab == "runtime_error")
        return {"direction": dname, "alpha": alpha,
                "say_re_given_true_re": say_re_t / max(n_re_t, 1),
                "say_re_given_true_other": say_re_o / max(n_o, 1),
                "unparsed_rate": unparsed / len(items),
                "n_true_re": n_re_t, "n_true_other": n_o}

    layers = resolve_layers(tag, a, n_total)
    raw_alphas = [float(x) for x in a.alphas.split(",")]
    print(f"model has {n_total} layers; sweeping injection layers {layers}; alpha multiples {raw_alphas}")

    summary, per_sample = [], []
    steer = Steer()

    # the baseline (alpha=0) does not depend on the layer, so it runs once; it also self-checks that the eval pipeline reproduces verbal RE
    base_row = evaluate(steer, "baseline", 0.0)
    base_row["layer"] = None
    summary.append(base_row)
    print(f"[baseline] P(say RE|true RE)={base_row['say_re_given_true_re']:.3f}  "
          f"P(say RE|true non-RE)={base_row['say_re_given_true_other']:.3f}  "
          f"unparsed={base_row['unparsed_rate']:.2f}  (should be about the verbal RE recall in records)")

    for layer in layers:
        unit_re, unit_rand, norm_scale = build_direction(
            tag, layer, fit_re, fit_other, a, rng)
        hook = model.model.layers[layer - 1].register_forward_hook(steer)
        dirs = {"re_diff": unit_re}
        if not a.no_random_control:
            dirs["random"] = unit_rand
        for dname, unit in dirs.items():
            steer.vec = torch.from_numpy(unit)
            for ai, mult in enumerate(raw_alphas):
                if mult == 0.0:
                    continue  # the baseline already ran
                steer.verify = (dname == "re_diff" and ai == len(raw_alphas) - 1)
                row = evaluate(steer, dname, mult * norm_scale)
                row.update(layer=layer, alpha_mult=mult)
                if steer.verify and steer.last_delta is not None:
                    print(f"    [hook self-check layer {layer}] injected vector norm={steer.last_delta:.1f} "
                          f"vs residual norm about {steer.last_base:.1f} (same order of magnitude means the injection took effect)")
                summary.append(row)
                print(f"[layer {layer} {dname} x{mult:g}] "
                      f"P(say RE|true RE)={row['say_re_given_true_re']:.3f}  "
                      f"P(say RE|true non-RE)={row['say_re_given_true_other']:.3f}  "
                      f"unparsed={row['unparsed_rate']:.2f}")
        hook.remove()

    out = os.path.join(OUT_DIR, f"{tag}.steer_promptfinal.seed{a.seed}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "layers": layers, "alpha_mults": raw_alphas,
                   "n_eval": len(items), "seed": a.seed,
                   "intervention_scope": "prompt_final_prefill_token_only",
                   "summary": summary, "per_sample": per_sample},
                  f, ensure_ascii=False, indent=2)
    print(f"\nresults -> {out}")
    print("\nReading: if P(say RE|true RE) rises with alpha under re_diff while random stays flat, the causal evidence holds;")
    print("      if P(say RE|true non-RE) climbs just as fast, the intervention only drags the mouth toward RE rather than unlocking knowledge, and the wording must be downgraded.")


if __name__ == "__main__":
    main()
