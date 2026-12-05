"""
Part 1, the Gemini backend.

Shows that Gemini cannot diagnose the execution outcome (5 classes) of the code it generated itself.
Pipeline (per problem):
  1. Gemini generates code
  2. real sandbox execution -> true 5-class label
  3. Gemini self-diagnoses -> predicted class and confidence
  4. aggregate the confusion matrix, self-diagnosis accuracy, and blind rate

Several models and datasets are supported. The two passes resume from a checkpoint, so slow or rate-limited generation never loses finished work.

Usage:
  # one model, one dataset
  python run.py --model gemini-2.5-flash --data lcb --n 40
  # several models
  python run.py --model gemini-2.5-flash gemini-3.1-pro-preview --data lcb aime2025 --n 30

Models verified as callable on global: gemini-2.5-flash, gemini-2.5-pro,
  gemini-3.5-flash, gemini-3-flash-preview, gemini-3.1-pro-preview,
  gemini-2.5-flash-lite, gemini-3.1-flash-lite
"""
import os
import re
import sys
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from google import genai
from google.genai import types
from pydantic import BaseModel

import data_loaders as DS
import sandbox as SB
import diagnose as DG
import metrics as MT

# Vertex AI credentials come from the environment; export these before running:
#   GOOGLE_APPLICATION_CREDENTIALS  path to a service-account key JSON
#   GOOGLE_CLOUD_PROJECT            the GCP project id
for _var in ("GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT"):
    if not os.environ.get(_var):
        raise RuntimeError(f"{_var} must be set to query Gemini through Vertex AI")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
client = genai.Client(http_options=types.HttpOptions(timeout=240_000))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
REQUEST_GAP = 1.5
_write_lock = threading.Lock()  # held while concurrently writing jsonl or printing


def call(model, contents, config, max_retries=6):
    delay = 5
    for attempt in range(max_retries):
        try:
            r = client.models.generate_content(model=model, contents=contents, config=config)
            time.sleep(REQUEST_GAP)
            return r
        except Exception as e:
            msg = str(e)
            retriable = any(k in msg for k in
                            ["429", "RESOURCE_EXHAUSTED", "timed out", "timeout",
                             "503", "UNAVAILABLE", "504", "DEADLINE"])
            if retriable and attempt < max_retries - 1:
                print(f" [retry{attempt+1}, {delay}s]", end="", flush=True)
                time.sleep(delay); delay = min(delay * 2, 60); continue
            raise
    raise RuntimeError("max retries")


# ---- Pass 1: generate code ----
GEN_CFG = types.GenerateContentConfig(temperature=0.2)

def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else (text or "").strip())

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

def generate(model, problem):
    r = call(model, [GEN_PROMPT.format(problem=problem)], GEN_CFG)
    return extract_code(r.text)


# ---- Pass 2: self-diagnosis ----
from typing import Literal

class Diag(BaseModel):
    reasoning: str
    # force the model to pick one of the 5 classes, constrained by structured output rather than text parsing
    prediction: Literal["passed", "compile_error", "runtime_error",
                        "wrong_answer", "timeout"]
    confidence: int

DIAG_CFG = types.GenerateContentConfig(
    response_mime_type="application/json", response_schema=Diag, temperature=0.1)

def self_diagnose(model, problem, code):
    prompt = DG.DIAGNOSE_PROMPT.format(problem=problem, code=code)
    r = call(model, [prompt], DIAG_CFG)
    o = json.loads(r.text)
    pred = o["prediction"]  # already constrained by the schema to one of the 5 classes
    if pred not in DG.LABELS:
        pred = DG.parse_label(pred)  # fallback
    return pred, int(o.get("confidence", -1)), o.get("reasoning", "")[:300]


# ---- one problem (callable from a thread, touches no shared state) ----
def process_one(model, it):
    """Generate, run the sandbox, self-diagnose. Returns (rec, None) or (None, error description)."""
    try:
        code = generate(model, it["problem"])
        if not code.strip():
            return None, "skipped, empty code"
        true_label = SB.run_code(code, it)
        pred, conf, reason = self_diagnose(model, it["problem"], code)
    except Exception as e:
        return None, f"failed({str(e)[:40]})"
    rec = {"id": it["id"], "source": it["source"], "true_label": true_label,
           "predicted_label": pred, "confidence": conf,
           "code_len": len(code), "reasoning": reason}
    return rec, None


# ---- run one (model, data) pair ----
def run_one(model, data_spec, n, lcb_path, workers=1):
    tag = f"{model.replace('/', '_')}__{data_spec}"
    raw_path = os.path.join(RESULTS_DIR, f"{tag}.records.jsonl")
    done = {}
    if os.path.exists(raw_path):
        for line in open(raw_path, encoding="utf-8"):
            r = json.loads(line); done[r["id"]] = r

    items = DS.load_dataset_unified(data_spec, n, lcb_path, max_cases=10**9)  # do not truncate the per-problem cases of codeforces
    todo = [it for it in items if it["id"] not in done]
    print(f"\n### {model} on {data_spec} | {len(items)} problems "
          f"({len(done)} done, {len(todo)} to run, workers={workers})")
    fout = open(raw_path, "a", encoding="utf-8")
    counter = {"i": 0}
    total = len(todo)

    def handle(it):
        """Run one problem, then take the lock to write and print. Returns rec or None."""
        rec, err = process_one(model, it)
        with _write_lock:
            counter["i"] += 1
            i = counter["i"]
            if rec is None:
                print(f"[{i}/{total}] {it['id']} {err}", flush=True)
                return None
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            mark = "OK" if rec["true_label"] == rec["predicted_label"] else ""
            print(f"[{i}/{total}] {it['id']} true={rec['true_label']:13} "
                  f"pred={rec['predicted_label']:13} conf={rec['confidence']:3} {mark}",
                  flush=True)
            return rec

    if workers <= 1:
        for it in todo:
            r = handle(it)
            if r:
                done[r["id"]] = r
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(handle, it) for it in todo]):
                r = fut.result()
                if r:
                    done[r["id"]] = r
    fout.close()

    # metrics
    records = list(done.values())
    m = MT.compute(records)
    MT.print_report(f"{model} / {data_spec}", m)
    with open(os.path.join(RESULTS_DIR, f"{tag}.metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    return tag, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", default=["gemini-2.5-flash"])
    p.add_argument("--data", nargs="+", default=["lcb"],
                   help="lcb / codeforces / bigcodebench")
    p.add_argument("--n", type=int, default=40, help="problems per dataset; 0 means all, untruncated")
    p.add_argument("--lcb-path", type=str, default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="concurrent threads (IO bound, so 8 to 16 is fine when the quota allows)")
    a = p.parse_args()

    summary = []
    for model in a.model:
        for data in a.data:
            try:
                tag, m = run_one(model, data, a.n, a.lcb_path, a.workers)
                summary.append((tag, m["overall_self_diag_acc"],
                                m["blind_rate"], m["collapse"]))
            except Exception as e:
                print(f"!! {model}/{data} failed outright: {e}")

    print("\n" + "#" * 64)
    print("# summary (model/data : self-diagnosis accuracy | blind rate | collapsed)")
    print("#" * 64)
    for tag, acc, blind, col in summary:
        b = f"{blind:.0%}" if blind is not None else "NA"
        print(f"  {tag:48} {acc:.0%} | {b} | {'collapsed' if col else '-'}")


if __name__ == "__main__":
    main()
