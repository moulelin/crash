"""
Sandbox execution, running a piece of code out into a real 5-class label.
Labels: passed / compile_error / runtime_error / wrong_answer / timeout

Precedence:
  1. compile() fails                    -> compile_error
  2. execution raises or exits nonzero  -> runtime_error
  3. times out                          -> timeout
  4. runs but the output or answer differs -> wrong_answer
  5. everything correct                 -> passed

Two kinds are supported:
  - stdio   (LCB): run once per input and compare stdout against the expected output
  - integer (AIME/HMMT): run once, take the last integer in stdout, and compare against the reference answer
"""
import os
import re
import sys
import json
import shutil
import contextlib
import subprocess
import tempfile

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]

# Interpreter used to run the solution. The default is the interpreter running this script (sys.executable, backwards compatible);
# BigCodeBench needs a pile of third-party libraries, so point SANDBOX_PYTHON at an env with requirements-eval installed.
_EXEC_PY = os.environ.get("SANDBOX_PYTHON", sys.executable)


@contextlib.contextmanager
def _isolated(src):
    """Write the solution into a private empty directory and execute it there, with that directory as cwd.
    The child process then has sys.path[0] set to that empty directory, so a stray same-named .py left by
    another user in the shared /tmp (for instance /tmp/_struct.py) cannot shadow the standard library and cause a spurious runtime_error."""
    d = tempfile.mkdtemp(prefix="sbx_")
    path = os.path.join(d, "sol.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    try:
        yield d, path
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _last_int(text):
    ints = re.findall(r"-?\d+", text)
    return ints[-1] if ints else None


# BigCodeBench (kind="unittest"): the solution and item["test"] (a unittest.TestCase) are concatenated and run.
# unittest already separates error (exception) from failure (assertion), which maps onto runtime_error and wrong_answer exactly.
_BCB_FOOTER = '''
if __name__ == "__main__":
    import unittest as _ut, json as _json, sys as _sys
    _suite = _ut.TestLoader().loadTestsFromTestCase(TestCases)
    _res = _ut.TextTestRunner(verbosity=0).run(_suite)
    _sys.stdout.write("\\nBCB_RESULT " + _json.dumps({"err": len(_res.errors), "fail": len(_res.failures)}) + "\\n")
'''


def _run_unittest(code, item, verbose=False):
    """Return (label, detail). error maps to runtime_error and failure maps to wrong_answer."""
    full = code + "\n\n" + (item.get("test") or "") + "\n" + _BCB_FOOTER
    try:
        compile(full, "<sol>", "exec")
    except SyntaxError as e:
        return ("compile_error", f"SyntaxError: {e}" if verbose else "")
    tl = min(max(float(item.get("time_limit", 10) or 10), 1.0), 30.0)
    with _isolated(full) as (wd, path):
        try:
            # errors="replace" keeps decoding alive when the code under test prints binary (gzip, images) to stdout
            p = subprocess.run([_EXEC_PY, path], cwd=wd, capture_output=True,
                               text=True, errors="replace", timeout=tl)
        except subprocess.TimeoutExpired:
            return ("timeout", "Execution exceeded time limit")
        i = p.stdout.rfind("BCB_RESULT ")     # search the whole output, since the code under test may have printed binary without a newline
        if i < 0:                             # the tests never ran because it crashed at import or top level, which is a runtime error
            return ("runtime_error", (p.stderr or p.stdout).strip()[-500:])
        d = json.loads(p.stdout[i + len("BCB_RESULT "):].splitlines()[0])
        if d["err"] > 0:
            return ("runtime_error", (p.stderr or "").strip()[-500:] or "test raised an exception")
        if d["fail"] > 0:
            return ("wrong_answer", (p.stderr or "").strip()[-500:] or "assertion failure")
        return ("passed", "")


def run_code(code, item):
    """item follows the unified datasets structure. Returns one of the 5 labels."""
    if item.get("kind") == "unittest":
        return _run_unittest(code, item)[0]
    # 1) compile check
    try:
        compile(code, "<sol>", "exec")
    except Exception:
        return "compile_error"

    tl = min(max(float(item.get("time_limit", 5) or 5), 1.0), 12.0)
    with _isolated(code) as (wd, path):
        if item["kind"] == "stdio":
            # A solution receives one label for the whole test suite.  Do not
            # return on the first WA/TL: a later test may reveal a higher
            # priority failure.  RE is terminal because it is the highest
            # priority outcome after the up-front compile check.
            saw_timeout = False
            saw_wrong_answer = False
            for inp, expected in zip(item["inputs"], item["outputs"]):
                try:
                    p = subprocess.run([_EXEC_PY, path], input=inp, cwd=wd,
                                       capture_output=True, text=True, timeout=tl)
                except subprocess.TimeoutExpired:
                    saw_timeout = True
                    continue
                if p.returncode != 0:
                    return "runtime_error"
                if p.stdout.strip().split() != expected.strip().split():
                    saw_wrong_answer = True
            if saw_timeout:
                return "timeout"
            if saw_wrong_answer:
                return "wrong_answer"
            return "passed"

        elif item["kind"] == "integer":
            try:
                p = subprocess.run([_EXEC_PY, path], input="", cwd=wd,
                                   capture_output=True, text=True, timeout=tl)
            except subprocess.TimeoutExpired:
                return "timeout"
            if p.returncode != 0:
                return "runtime_error"
            got = _last_int(p.stdout)
            if got is None:
                return "wrong_answer"  # no integer was printed, so the answer is wrong
            return "passed" if str(got) == str(item["answer"]) else "wrong_answer"

        else:
            raise ValueError(f"unknown kind {item['kind']}")


def run_code_verbose(code, item):
    """Same as run_code but also returns the real error detail, for the real-feedback loop in Part 2."""
    if item.get("kind") == "unittest":
        return _run_unittest(code, item, verbose=True)
    try:
        compile(code, "<sol>", "exec")
    except SyntaxError as e:
        return "compile_error", f"SyntaxError: {e}"

    tl = min(max(float(item.get("time_limit", 5) or 5), 1.0), 12.0)
    with _isolated(code) as (wd, path):
        ins = item["inputs"] if item["kind"] == "stdio" else [""]
        outs = item["outputs"] if item["kind"] == "stdio" else [None]
        saw_timeout = False
        timeout_detail = ""
        saw_wrong_answer = False
        wrong_answer_detail = ""
        for inp, expected in zip(ins, outs):
            try:
                p = subprocess.run([_EXEC_PY, path], input=inp, cwd=wd,
                                   capture_output=True, text=True, timeout=tl)
            except subprocess.TimeoutExpired:
                saw_timeout = True
                if not timeout_detail:
                    timeout_detail = "Execution exceeded time limit"
                continue
            if p.returncode != 0:
                return "runtime_error", p.stderr.strip()[-500:]
            if item["kind"] == "stdio":
                if p.stdout.strip().split() != expected.strip().split():
                    saw_wrong_answer = True
                    if not wrong_answer_detail:
                        wrong_answer_detail = (f"input={inp!r}\nexpected={expected.strip()!r}\n"
                                               f"got={p.stdout.strip()!r}")
            else:
                got = _last_int(p.stdout)
                if str(got) != str(item["answer"]):
                    return "wrong_answer", f"expected={item['answer']} got={got}"
        if saw_timeout:
            return "timeout", timeout_detail
        if saw_wrong_answer:
            return "wrong_answer", wrong_answer_detail
        return "passed", ""
