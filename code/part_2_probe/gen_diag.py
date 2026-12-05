"""
Stage 1 (GPU, vLLM): rerun the part_1 data, meeting every hard requirement of the study design.

Differences from part_1/qwen/run.py:
  1. k>=5 code samples per problem (temperature>0), the only source of the within-problem control (its gold version)
  2. records store every field: source code, problem statement, full reasoning, finish_reason, avg_logprob
  3. max_tokens is raised (4096 by default) and samples with finish_reason=length are marked truncated and dropped downstream,
     which closes off the objection that the CE paradox rests on a truncation artifact
  4. the sandbox runs in parallel (k times the samples makes serial execution far too slow)

Output: results/records/{model_tag}__{data}.records.jsonl (every downstream stage depends on this file alone)

Usage (run by the user on 2x H100):
  python gen_diag.py --model Qwen/Qwen3-8B --data lcb codeforces --n 450 --k 5 --tp 2
"""
import os
import re
import sys
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import data_loaders as DS  # noqa: E402
import sandbox as SB       # noqa: E402
import metrics as MT       # noqa: E402
import diagnose as DG      # noqa: E402
import prompts as PR       # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results", "records")
os.makedirs(RESULTS_DIR, exist_ok=True)

LABELS = PR.LABELS


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else (text or "").strip())


def parse_diag_json(text):
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        o = json.loads(m.group(0)) if m else {}
    except Exception:
        o = {}
    pred = DG.parse_label(str(o.get("prediction", text)))
    try:
        conf = int(o.get("confidence", -1))
    except Exception:
        conf = -1
    return pred, conf, str(o.get("reasoning", ""))


def _sandbox_one(args):
    code, item = args
    if not code.strip():
        return "compile_error"
    return SB.run_code(code, item)


def run_sandbox_parallel(codes, items, workers):
    print(f"  sandbox: running {len(codes)} programs (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sandbox_one, zip(codes, items), chunksize=4))


def macro_f1(records):
    """Simple macro-F1 (the main metric), without a sklearn dependency."""
    f1s = []
    for lab in LABELS:
        tp = sum(1 for r in records if r["true_label"] == lab and r["predicted_label"] == lab)
        fp = sum(1 for r in records if r["true_label"] != lab and r["predicted_label"] == lab)
        fn = sum(1 for r in records if r["true_label"] == lab and r["predicted_label"] != lab)
        if tp + fn == 0:
            continue  # no true samples in this class, so it does not count
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def run_model(model_id, a):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    try:
        from vllm.sampling_params import StructuredOutputsParams as _StructParams
        _struct_kw = "structured_outputs"
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams as _StructParams
        _struct_kw = "guided_decoding"

    print(f"\n{'='*60}\nloading model {model_id} (tp={a.tp})\n{'='*60}")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # clamp max_model_len to the model's real context (OLMo-2 and others have only 4096, and vLLM rejects a hard 16384).
    from transformers import AutoConfig
    from vllm import TokensPrompt
    try:
        _cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        _model_ctx = int(getattr(_cfg, "max_position_embeddings", a.max_model_len) or a.max_model_len)
    except Exception:
        _model_ctx = a.max_model_len
    max_model_len = min(a.max_model_len, _model_ctx)
    # the generation and diagnosis budgets are clamped along with it to leave room for the prompt; large-context models (Qwen, Llama) never trigger this and behave identically.
    gen_max_tokens = min(a.gen_max_tokens, max(1024, max_model_len // 2))
    diag_max_tokens = min(a.diag_max_tokens, max(512, max_model_len // 2))
    gen_prompt_cap = max_model_len - gen_max_tokens
    diag_prompt_cap = max_model_len - diag_max_tokens
    if max_model_len != a.max_model_len:
        print(f"[ctx] {model_id}: max_model_len {a.max_model_len}->{max_model_len} "
              f"(gen<= {gen_max_tokens}, diag<= {diag_max_tokens}, "
              f"prompt cap gen/diag {gen_prompt_cap}/{diag_prompt_cap})")

    def _as_prompt(text, cap):
        """chat text -> token_ids, left-truncated when too long so the tail survives (generation marker plus the end of the problem), which stops vLLM rejecting the request."""
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) > cap:
            ids = ids[-cap:]
        return TokensPrompt(prompt_token_ids=ids)

    llm = LLM(model=model_id, tensor_parallel_size=a.tp, trust_remote_code=True,
              max_model_len=max_model_len, gpu_memory_utilization=a.gpu_mem,
              dtype="bfloat16")

    # logprobs=0 records the logprob of sampled tokens only, which keeps cumulative_logprob non-None
    # (vLLM V1 skips it when logprobs is not passed); avg_logprob is a required RQ4 baseline
    gen_sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95,
                            max_tokens=gen_max_tokens, seed=a.seed, logprobs=0)
    diag_schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "prediction": {"type": "string", "enum": LABELS},
            "confidence": {"type": "integer"},
        },
        "required": ["prediction", "confidence"],
    }
    diag_sp = SamplingParams(
        temperature=0.1, max_tokens=diag_max_tokens,
        **{_struct_kw: _StructParams(json=diag_schema)})

    summary = []
    for data_spec in a.data:
        tag = f"{model_id.replace('/', '_')}__{data_spec}"
        raw_path = os.path.join(RESULTS_DIR, f"{tag}.records.jsonl")
        done = {}
        if os.path.exists(raw_path):
            for line in open(raw_path, encoding="utf-8"):
                r = json.loads(line)
                done[r["sample_id"]] = r

        items = DS.load_dataset_unified(data_spec, a.n, a.lcb_path)
        # to run = the k_index samples this problem is still missing
        todo = []  # (item, missing_k_indices)
        for it in items:
            missing = [j for j in range(a.k) if f"{it['id']}#s{j}" not in done]
            if missing:
                todo.append((it, missing))
        print(f"\n### {model_id} on {data_spec} | {len(items)} problems x k={a.k} "
              f"({sum(len(m) for _, m in todo)} samples to run)")

        if todo:
            # === 1. batch generation: one prompt per problem, n=k outputs ===
            gen_prompts = [_as_prompt(PR.build_gen_prompt(tok, it), gen_prompt_cap)
                           for it, _ in todo]
            gen_out = llm.generate(gen_prompts, gen_sp)

            samples = []  # flattened to sample level
            for (it, missing), out in zip(todo, gen_out):
                for j in missing:
                    o = out.outputs[j]
                    code = extract_code(o.text)
                    n_tok = max(1, len(o.token_ids))
                    samples.append({
                        "item": it, "k_index": j,
                        "code": code,
                        "finish_reason": o.finish_reason,
                        "truncated": o.finish_reason == "length",
                        "avg_logprob": (o.cumulative_logprob / n_tok
                                        if o.cumulative_logprob is not None else None),
                    })

            # === 2. parallel sandbox execution ===
            true_labels = run_sandbox_parallel(
                [s["code"] for s in samples], [s["item"] for s in samples],
                a.sandbox_workers)

            # === 3. batch self-diagnosis ===
            diag_prompts = [_as_prompt(
                PR.build_diag_prompt(tok, s["item"]["problem"], s["code"]),
                diag_prompt_cap) for s in samples]
            diag_out = llm.generate(diag_prompts, diag_sp)

            # === 4. write records (all fields) ===
            with open(raw_path, "a", encoding="utf-8") as fout:
                for s, tl, dout in zip(samples, true_labels, diag_out):
                    it = s["item"]
                    pred, conf, reason = parse_diag_json(dout.outputs[0].text)
                    rec = {
                        "sample_id": f"{it['id']}#s{s['k_index']}",
                        "problem_id": it["id"],
                        "source": it["source"],
                        "group": PR.group_key(it["id"], it["source"]),
                        "rating": it.get("rating"),
                        "k_index": s["k_index"],
                        "problem": it["problem"],
                        "code": s["code"],
                        "code_len": len(s["code"]),
                        "finish_reason": s["finish_reason"],
                        "truncated": s["truncated"],
                        "avg_logprob": s["avg_logprob"],
                        "true_label": tl,
                        "predicted_label": pred,
                        "confidence": conf,
                        "reasoning": reason,
                        "diag_finish_reason": dout.outputs[0].finish_reason,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[rec["sample_id"]] = rec

        # === metrics (reported after dropping truncated samples) ===
        clean = [r for r in done.values() if not r.get("truncated")]
        m = MT.compute(clean)
        m["macro_f1"] = macro_f1(clean)
        m["n_truncated_dropped"] = len(done) - len(clean)
        MT.print_report(f"{model_id} / {data_spec} (dropped {m['n_truncated_dropped']} truncated)", m)
        print(f"verbal self-diagnosis macro-F1: {m['macro_f1']:.3f}")
        with open(os.path.join(RESULTS_DIR, f"{tag}.metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        summary.append((tag, m["macro_f1"], m["blind_rate"], m["n_truncated_dropped"]))

    del llm
    try:
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
    except Exception:
        pass
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--data", nargs="+", default=["lcb", "codeforces"])
    p.add_argument("--n", type=int, default=450, help="problems per dataset")
    p.add_argument("--k", type=int, default=5, help="samples per problem (the within-problem control)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gen-max-tokens", type=int, default=4096,
                   help="raise this to eliminate truncation-induced CE")
    p.add_argument("--diag-max-tokens", type=int, default=1024)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--sandbox-workers", type=int, default=16)
    p.add_argument("--lcb-path", type=str, default=None)
    a = p.parse_args()

    all_summary = []
    for model_id in a.model:
        all_summary.extend(run_model(model_id, a))

    print("\n" + "#" * 64)
    print("# summary (model/data : verbal macro-F1 | blind rate | truncated dropped)")
    print("#" * 64)
    for tag, f1, blind, ntr in all_summary:
        b = f"{blind:.0%}" if blind is not None else "NA"
        print(f"  {tag:52} {f1:.3f} | {b} | {ntr}")


if __name__ == "__main__":
    main()
