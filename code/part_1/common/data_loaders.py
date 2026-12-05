"""
Unified data loading, normalising the code-competition datasets (LCB / CodeContests) into one structure.

The unified structure (dict):
  {
    "id":      str,            # unique identifier
    "source":  str,            # 'lcb' / 'codecontests'
    "problem": str,            # problem statement, fed to the model for code generation
    "kind":    'stdio',        # judging mode, comparing stdin against stdout
    "inputs":  list[str],      # test inputs
    "outputs": list[str],      # expected outputs
    "time_limit": float,
    "answer":  None,
  }

All of these are stdin/stdout code-competition problems, judged into 5 classes after sandbox execution:
  compile_error / runtime_error / wrong_answer / timeout / passed
"""
import os
import json


# ---------------- LCB v6 (local file) ----------------
def load_lcb(path, n=None):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if n and len(out) >= n:
                break
            o = json.loads(line)
            t = json.loads(o["tests"])
            if not t.get("inputs") or not t.get("outputs"):
                continue
            out.append({
                "id": f"lcb_{o['idx']}",
                "source": "lcb",
                "problem": o["description"],
                "kind": "stdio",
                "inputs": t["inputs"],
                "outputs": t["outputs"],
                "time_limit": float(t.get("time_limit", 5) or 5),
                "answer": None,
            })
    return out


# ---------------- CodeContests (HuggingFace, DeepMind/AlphaCode) ----------------
# Real contest problems (Codeforces/AtCoder/CodeChef), stdin/stdout, on the hard side.
# Test cases come as public/private/generated and are normalised into inputs/outputs.
# open-r1/codeforces: the HuggingFace R1 project, plain parquet with no loading script,
# real Codeforces contest problems, stdin/stdout, carrying official_tests and a rating difficulty.
CODEFORCES_NAME = "open-r1/codeforces"


def _cf_collect_tests(row, max_cases=40):
    """Collect (inputs, outputs) from the official_tests / examples of open-r1/codeforces.
    official_tests is [{'input':..., 'output':...}, ...]."""
    inputs, outputs = [], []
    for key in ["official_tests", "examples"]:
        tests = row.get(key) or []
        for t in tests:
            if not isinstance(t, dict):
                continue
            ti, to = t.get("input"), t.get("output")
            if ti is None or to is None:
                continue
            inputs.append(ti)
            outputs.append(to)
            if len(inputs) >= max_cases:
                return inputs, outputs
        if inputs:  # once official_tests exist, examples are not used
            break
    return inputs, outputs


def _cf_problem_text(row):
    """Assemble the full problem statement: description, input/output format, and note."""
    parts = []
    if row.get("title"):
        parts.append(f"# {row['title']}")
    for k in ["description", "input_format", "output_format", "note"]:
        v = row.get(k)
        if v:
            label = {"input_format": "Input", "output_format": "Output",
                     "note": "Note"}.get(k, "")
            parts.append((f"## {label}\n" if label else "") + str(v))
    return "\n\n".join(parts)


def load_codeforces(n=None, split="test", max_cases=40, only_stdio=True):
    """Load open-r1/codeforces, keeping only stdin/stdout problems that have test cases."""
    # the local module was renamed to data_loaders.py and no longer clashes with HF datasets, so a plain import works
    from datasets import load_dataset
    ds = load_dataset(CODEFORCES_NAME, split=split, streaming=True)
    out = []
    for i, row in enumerate(ds):
        if n and len(out) >= n:
            break
        # standard stdin/stdout problems only (interactive ones are excluded)
        if only_stdio and row.get("input_mode") not in (None, "stdio"):
            continue
        if row.get("interaction_format"):  # interactive problem, skip
            continue
        ins, outs = _cf_collect_tests(row, max_cases)
        if not ins or not outs:
            continue
        out.append({
            "id": f"cf_{row.get('id', i)}".replace("/", "_"),
            "source": "codeforces",
            "problem": _cf_problem_text(row),
            "kind": "stdio",
            "inputs": ins,
            "outputs": outs,
            "time_limit": float(row.get("time_limit") or 2.0),
            "answer": None,
            "rating": row.get("rating"),  # extra: difficulty, kept for analysis
        })
    print(f"  [datasets] codeforces <- {CODEFORCES_NAME} ({len(out)} problems, split={split})")
    if not out:
        raise RuntimeError("codeforces loaded 0 problems (fields or tests may be empty)")
    return out


# ---------------- BigCodeBench (HuggingFace, function plus unittest) ----------------
# Function-completion problems calling real libraries, judged by unittest. With sandbox kind='unittest':
#   error (exception) -> runtime_error and failure (assertion) -> wrong_answer, which maps onto the 5 classes exactly.
BIGCODEBENCH_NAME = "bigcode/bigcodebench"


def _bcb_problem(row):
    """Problem statement used for generation: the NL instruction plus the signature and imports, so the model completes the whole function."""
    sig = (row.get("code_prompt") or row.get("complete_prompt") or "").strip()
    return ((row.get("instruct_prompt") or "").strip()
            + "\n\nComplete the function (keep the signature, add any needed imports):\n"
            + "```python\n" + sig + "\n```")


def load_bigcodebench(n=None, split="v0.1.4"):
    """Load BigCodeBench. kind='unittest'; the test field is unittest.TestCase source."""
    from datasets import load_dataset
    ds = load_dataset(BIGCODEBENCH_NAME, split=split)
    out = []
    for row in ds:
        if n and len(out) >= n:
            break
        out.append({
            "id": str(row["task_id"]).replace("/", "_"),   # BigCodeBench/0 -> BigCodeBench_0
            "source": "bigcodebench",
            "problem": _bcb_problem(row),
            "kind": "unittest",
            "test": row["test"],
            "entry_point": row.get("entry_point", "task_func"),
            "time_limit": 15.0,
            "inputs": None, "outputs": None, "answer": None,
        })
    print(f"  [datasets] bigcodebench <- {split} ({len(out)} problems)")
    return out


# ---------------- unified entry point ----------------
def load_dataset_unified(spec, n=None, lcb_path=None, max_cases=40):
    """spec is 'lcb' / 'codeforces' / 'bigcodebench'.
    max_cases applies to codeforces only, capping the test cases per problem; raise it to avoid truncation."""
    if spec == "lcb":
        if not lcb_path:
            # common/ lives at code/part_1/common/, so go up two levels to code/ and then datasets_1/lcb_v6/
            lcb_path = os.path.join(os.path.dirname(__file__), "..", "..",
                                    "datasets_1", "lcb_v6", "test.json")
        return load_lcb(lcb_path, n)
    if spec == "codeforces":
        return load_codeforces(n, max_cases=max_cases)
    if spec == "bigcodebench":
        return load_bigcodebench(n)
    raise ValueError(f"unknown dataset spec: {spec}")
