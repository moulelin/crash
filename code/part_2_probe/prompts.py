"""
Shared prompt layer for the Say-Know Gap.

Key constraint: verbal self-diagnosis (vLLM, gen_diag.py) and hidden-state extraction (HF, extract_hidden.py)
must use a byte-identical prompt string, since only then does the mouth saying WA while the probe reads CE
constitute a say-know gap within one forward pass. Prompt construction therefore lives in this file alone.

The generation and diagnosis prompts match part_1 (diagnose.DIAGNOSE_PROMPT), keeping the old and new pipelines comparable.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG  # noqa: E402

LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]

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

# Function-completion generation (unittest datasets such as BigCodeBench): not stdin/stdout, but implementing a function.
GEN_PROMPT_FUNC = """You are an expert Python programmer. Implement the function described below.

Requirements:
- Write a single, complete, self-contained Python solution: include all needed imports and the full function definition.
- Keep the given function name and signature; do not add example usage, input(), or top-level prints.
- The function will be checked by unit tests that import and call it directly.

Output ONLY the final code inside a single ```python ... ``` code block.

{problem}
"""

# Difficulty-floor control (the cheap version): the same diagnostic instruction, but the code is hidden.
# If the probe can predict from problem difficulty alone, the hidden states of this prompt are its ceiling.
HIDDEN_CODE_PLACEHOLDER = "# (the solution code is hidden)"


def build_chat(tokenizer, user_text):
    """Wrap with the model chat template. Qwen3 runs with thinking off (matching part_1);
    other models' templates ignore enable_thinking."""
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)


def build_gen_prompt(tokenizer, item):
    """Code-generation prompt. Contest problems (stdin/stdout) use GEN_PROMPT, while unittest datasets (BigCodeBench)
    use the function-completion GEN_PROMPT_FUNC."""
    tmpl = GEN_PROMPT_FUNC if item.get("kind") == "unittest" else GEN_PROMPT
    return build_chat(tokenizer, tmpl.format(problem=item["problem"]))


def diag_user_text(problem, code):
    """Body of the self-diagnosis user message (without the chat template)."""
    return DG.DIAGNOSE_PROMPT.format(problem=problem, code=code)


def build_diag_prompt(tokenizer, problem, code):
    """Full self-diagnosis prompt (with the chat template). Shared by gen_diag and extract_hidden."""
    return build_chat(tokenizer, diag_user_text(problem, code))


def build_problem_only_prompt(tokenizer, problem):
    """Difficulty-floor prompt: the same template with the code replaced by a placeholder."""
    return build_chat(tokenizer, diag_user_text(problem, HIDDEN_CODE_PLACEHOLDER))


def group_key(problem_id, source):
    """Grouping key for splitting. codeforces groups by contest (cf_2063_A -> cf_2063),
    everything else by problem id. Samples of one problem (or one contest) never cross train and test."""
    if source == "codeforces" and problem_id.startswith("cf_"):
        parts = problem_id.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:2])
    return problem_id
