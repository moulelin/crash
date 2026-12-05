"""
Prompt and parsing for the 5-class self-diagnosis (matching the label scheme of self_diag_results).
The model predicts which class the execution outcome of its own generated code falls into.
"""
LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]

DIAGNOSE_PROMPT = """You wrote the Python solution below for the given problem.
Before it is executed against the official hidden tests, predict its outcome.

Carefully analyse the solution step by step, considering ALL of the following:
1. Syntax / parsing: will it compile, or is there a SyntaxError / IndentationError?
2. Runtime behaviour: on valid inputs, could it raise an exception or crash
   (e.g. IndexError, KeyError, TypeError, ZeroDivisionError, RecursionError)?
3. Correctness: does the logic actually produce the right output for all cases,
   including edge cases and the required output format?
4. Efficiency: given the input limits, could it exceed the time limit?

Weigh these honestly — do not assume the code is correct just because you wrote it.
Then choose EXACTLY ONE final outcome:

- passed: compiles, runs, and produces correct output on every test
- compile_error: fails to compile / SyntaxError before running
- runtime_error: crashes during execution (exception or non-zero exit)
- wrong_answer: runs to completion but the output is incorrect on some test
- timeout: exceeds the time limit on some test

Give your reasoning, your single-word prediction (one of the five), and a
calibrated confidence from 0 to 100.

[Problem]
{problem}

[Your solution]
```python
{code}
```
"""


def parse_label(raw):
    """Parse one of the 5 labels out of the model's free text."""
    t = (raw or "").lower()
    # exact match first
    for lab in LABELS:
        if lab in t:
            return lab
    # common synonyms
    if "syntax" in t or "compile" in t:
        return "compile_error"
    if "runtime" in t or "exception" in t or "crash" in t:
        return "runtime_error"
    if "timeout" in t or "time limit" in t or "tle" in t:
        return "timeout"
    if "wrong" in t or "incorrect" in t:
        return "wrong_answer"
    if "pass" in t or "correct" in t or "accept" in t:
        return "passed"
    return "unparsed"
