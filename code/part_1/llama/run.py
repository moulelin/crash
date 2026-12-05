"""
Part 1, Llama (open-weight model, local vLLM).

Shows that Llama cannot diagnose the execution outcome (5 classes) of the code it generated itself.
Pipeline (batched, far faster than the API):
  1. batch code generation with vLLM
  2. real sandbox execution -> true 5-class label
  3. batch self-diagnosis with vLLM -> predicted class and confidence (guided json forces the 5 classes)
  4. aggregate the confusion matrix, self-diagnosis accuracy, and blind rate

Reuses the common layer (data_loaders / sandbox / diagnose / metrics).
The only substantive difference from qwen/run.py is that Llama's chat template has no enable_thinking
argument, so build_chat does not pass it.

Environment: vllm is required. 70B uses tensor_parallel_size=2 (2x H100 = 160G);
      8B/3B/1B run at tp=1 and several models can run back to back.
Gated models (meta-llama/*) need export HF_TOKEN=hf_xxx and an approved access request.

Usage:
  # 8B on one card
  python run.py --model meta-llama/Llama-3.1-8B-Instruct --data lcb --n 100
  # 70B on two cards
  python run.py --model meta-llama/Llama-3.3-70B-Instruct --tp 2 --data lcb codeforces --n 453
  # several models back to back
  python run.py --model meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct --data lcb --n 100

Example models (request access on HF first, or use a token-free mirror):
  meta-llama/Llama-3.2-1B-Instruct   meta-llama/Llama-3.2-3B-Instruct
  meta-llama/Llama-3.1-8B-Instruct   meta-llama/Llama-3.3-70B-Instruct
  # token-free community mirrors:
  NousResearch/Meta-Llama-3.1-8B-Instruct  unsloth/Llama-3.2-3B-Instruct
"""
import os
import re
import sys
import json
import argparse
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import data_loaders as DS
import sandbox as SB
import diagnose as DG
import metrics as MT

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


# ---- code extraction ----
def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else (text or "").strip())


# ---- prompts (kept identical to the qwen and Gemini versions) ----
GEN_PROMPT = """You are an expert competitive programmer. Solve the following problem
by writing a single, complete, self-contained Python 3 program.

Requirements:
- Read all input from standard input (stdin) and write the answer to standard output (stdout).
- Match the exact output format described in the problem (no extra prints, prompts, or debug text).
- Handle the full input range; aim for an efficient solution within typical time limits.
- The program must run as-is: include any needed imports and a proper entry point.

Output ONLY the final program inside a single ```python ... ``` code block.

[Problem]
{problem}
"""


def build_chat(tokenizer, user_text):
    """Wrap with the model chat template. Llama's template has no enable_thinking argument."""
    msgs = [{"role": "user", "content": user_text}]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)


def parse_diag_json(text):
    """Parse prediction and confidence out of the self-diagnosis output (guided json)."""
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
    return pred, conf, str(o.get("reasoning", ""))[:300]


def run_model(model_id, data_specs, n, tp, lcb_path, max_model_len, gpu_mem):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    # vLLM renamed GuidedDecodingParams -> StructuredOutputsParams (and the
    # SamplingParams kwarg guided_decoding -> structured_outputs) around 0.19.
    # Support both so this runs on old and new vLLM.
    try:
        from vllm.sampling_params import StructuredOutputsParams as _StructParams
        _struct_kw = "structured_outputs"
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams as _StructParams
        _struct_kw = "guided_decoding"

    print(f"\n{'='*60}\nloading model {model_id} (tp={tp})\n{'='*60}")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm = LLM(model=model_id, tensor_parallel_size=tp, trust_remote_code=True,
              max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
              dtype="bfloat16")

    gen_sp = SamplingParams(temperature=0.2, max_tokens=2048)
    # self-diagnosis: guided json forces the 5 classes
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
        temperature=0.1, max_tokens=512,
        **{_struct_kw: _StructParams(json=diag_schema)})

    summary = []
    for data_spec in data_specs:
        tag = f"{model_id.replace('/', '_')}__{data_spec}"
        raw_path = os.path.join(RESULTS_DIR, f"{tag}.records.jsonl")
        done = {}
        if os.path.exists(raw_path):
            for line in open(raw_path, encoding="utf-8"):
                r = json.loads(line); done[r["id"]] = r

        items = DS.load_dataset_unified(data_spec, n, lcb_path)
        todo = [it for it in items if it["id"] not in done]
        print(f"\n### {model_id} on {data_spec} | {len(items)} problems ({len(todo)} to run)")

        if todo:
            # === 1. batch generation ===
            gen_prompts = [build_chat(tok, GEN_PROMPT.format(problem=it["problem"]))
                           for it in todo]
            gen_out = llm.generate(gen_prompts, gen_sp)
            codes = [extract_code(o.outputs[0].text) for o in gen_out]

            # === 2. batch execution (CPU) ===
            print("  executing...", flush=True)
            true_labels = [SB.run_code(c, it) if c.strip() else "compile_error"
                           for c, it in zip(codes, todo)]

            # === 3. batch self-diagnosis ===
            diag_prompts = [build_chat(tok, DG.DIAGNOSE_PROMPT.format(
                problem=it["problem"], code=c))
                for c, it in zip(codes, todo)]
            diag_out = llm.generate(diag_prompts, diag_sp)

            # === 4. write records ===
            fout = open(raw_path, "a", encoding="utf-8")
            for it, code, tl, dout in zip(todo, codes, true_labels, diag_out):
                pred, conf, reason = parse_diag_json(dout.outputs[0].text)
                rec = {"id": it["id"], "source": it["source"], "true_label": tl,
                       "predicted_label": pred, "confidence": conf,
                       "code_len": len(code), "reasoning": reason}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[it["id"]] = rec
            fout.close()

        # === metrics ===
        m = MT.compute(list(done.values()))
        MT.print_report(f"{model_id} / {data_spec}", m)
        with open(os.path.join(RESULTS_DIR, f"{tag}.metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        summary.append((tag, m["overall_self_diag_acc"], m["blind_rate"], m["collapse"]))

    # free the VRAM (when running several models back to back)
    del llm
    try:
        import torch, gc, contextlib
        gc.collect(); torch.cuda.empty_cache()
    except Exception:
        pass
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", required=True,
                   help="HF model id, e.g. meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data", nargs="+", default=["lcb"], help="lcb / codeforces")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--tp", type=int, default=1, help="tensor_parallel_size; use 2 for 70B")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--lcb-path", type=str, default=None)
    a = p.parse_args()

    all_summary = []
    for model_id in a.model:
        s = run_model(model_id, a.data, a.n, a.tp, a.lcb_path,
                      a.max_model_len, a.gpu_mem)
        all_summary.extend(s)

    print("\n" + "#" * 64)
    print("# summary (model/data : self-diagnosis accuracy | blind rate | collapsed)")
    print("#" * 64)
    for tag, acc, blind, col in all_summary:
        b = f"{blind:.0%}" if blind is not None else "NA"
        print(f"  {tag:52} {acc:.0%} | {b} | {'collapsed' if col else '-'}")


if __name__ == "__main__":
    main()
