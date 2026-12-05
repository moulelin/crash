"""Verbal RE support, parsing, and clustered uncertainty for the 30 main cells.

LCB/Codeforces use the corrected-label nested OOF sample sets; BigCodeBench
uses the original fully nested OOF sample sets.  Bootstrap units match the
paper: problems for LCB/BCB and contests for Codeforces.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parents[2] / "paper"
OUT_JSON = ROOT / "results" / "paper" / "verbal_re_uncertainty.json"
OUT_TEX = PAPER / "tables" / "tab_verbal_uncertainty.tex"
B = 10_000
SEED = 2027
VALID = {"passed", "compile_error", "runtime_error", "wrong_answer", "timeout"}

MODELS = [
    ("Qwen3 family", "Qwen_Qwen3-0.6B", "Qwen3-0.6B"),
    ("Qwen3 family", "Qwen_Qwen3-1.7B", "Qwen3-1.7B"),
    ("Qwen3 family", "Qwen_Qwen3-4B", "Qwen3-4B"),
    ("Qwen3 family", "Qwen_Qwen3-8B", "Qwen3-8B"),
    ("Qwen3 family", "Qwen_Qwen3-14B", "Qwen3-14B"),
    ("Qwen3 family", "Qwen_Qwen3-32B", "Qwen3-32B"),
    ("Llama-3 family", "meta-llama_Llama-3.2-1B-Instruct", "Llama-3.2-1B"),
    ("Llama-3 family", "meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("Llama-3 family", "meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
    ("Llama-3 family", "meta-llama_Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]
DATA = [("lcb", "LCB"), ("codeforces", "CF"), ("bigcodebench", "BCB")]


def jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def safe_div(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def point_metrics(rows):
    y = np.asarray([r["true_label"] == "runtime_error" for r in rows])
    p = np.asarray([r["predicted_label"] == "runtime_error" for r in rows])
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    recall = tp / (tp + fn) if tp + fn else 0.0
    fa = fp / int(np.sum(~y)) if np.sum(~y) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return recall, fa, f1


def bootstrap(rows, seed):
    grouped = {}
    for r in rows:
        y = r["true_label"] == "runtime_error"
        p = r["predicted_label"] == "runtime_error"
        # tp, fp, fn, positives, negatives
        v = grouped.setdefault(r["group"], np.zeros(5, dtype=np.int64))
        v += np.asarray([y and p, (not y) and p, y and (not p), y, not y],
                        dtype=np.int64)
    counts = np.stack([grouped[k] for k in sorted(grouped)])
    rng = np.random.default_rng(seed)
    vals = []
    chunk = 500
    for start in range(0, B, chunk):
        n_draw = min(chunk, B - start)
        idx = rng.integers(0, len(counts), size=(n_draw, len(counts)))
        s = counts[idx].sum(axis=1)
        tp, fp, fn, pos, neg = (s[:, i] for i in range(5))
        recall = safe_div(tp, pos)
        fa = safe_div(fp, neg)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)
        vals.append(np.column_stack([recall, fa, f1]))
    vals = np.concatenate(vals)
    return {
        name: {
            "lo": float(np.percentile(vals[:, i], 2.5)),
            "hi": float(np.percentile(vals[:, i], 97.5)),
        }
        for i, name in enumerate(("recall", "false_alarm", "f1"))
    }


def load_cell(model, data):
    tag = f"{model}__{model}__{data}"
    if data in {"lcb", "codeforces"}:
        rec_path = ROOT / "results" / "relabel_stdio" / f"{model}__{data}.records.jsonl"
        oof_path = (ROOT / "results" / "relabel_stdio" / "nested" /
                    f"{tag}.last.nested_oof.jsonl")
    else:
        rec_path = ROOT / "results" / "records" / f"{model}__{data}.records.jsonl"
        oof_path = ROOT / "results" / "nested" / f"{tag}.last.nested_oof.jsonl"
    recs = {r["sample_id"]: r for r in jsonl(rec_path)}
    oof = jsonl(oof_path)
    rows = []
    for o in oof:
        r = recs[o["sample_id"]]
        pred = r.get("predicted_label")
        rows.append({
            "true_label": o["true_label"],
            "predicted_label": pred if pred in VALID else "unparsed",
            "parsed": pred in VALID,
            "group": o.get("group") or r["group"],
        })
    return rows


def ci_text(point, ci):
    return f"{point:.3f} [{ci['lo']:.3f},{ci['hi']:.3f}]"


def main():
    cells = []
    for model_no, (family, model, display) in enumerate(MODELS):
        for data_no, (data, data_display) in enumerate(DATA):
            rows = load_cell(model, data)
            recall, fa, f1 = point_metrics(rows)
            parsed = [r for r in rows if r["parsed"]]
            parsed_f1 = point_metrics(parsed)[2] if parsed else 0.0
            ci = bootstrap(rows, SEED + model_no * 10 + data_no)
            cell = {
                "family": family,
                "model": model,
                "display": display,
                "data": data,
                "data_display": data_display,
                "n": len(rows),
                "n_re": sum(r["true_label"] == "runtime_error" for r in rows),
                "n_unparsed": sum(not r["parsed"] for r in rows),
                "unparsed_rate": sum(not r["parsed"] for r in rows) / len(rows),
                "recall": recall,
                "false_alarm": fa,
                "f1": f1,
                "parsed_only_f1": parsed_f1,
                "ci": ci,
            }
            cells.append(cell)
            print(display, data_display, cell["n_re"], cell["unparsed_rate"],
                  ci_text(f1, ci["f1"]))

    rows_tex = []
    last_family = None
    for c in cells:
        if c["family"] != last_family:
            if last_family is not None:
                rows_tex.append(r"\addlinespace")
            rows_tex.append(
                rf"\multicolumn{{9}}{{l}}{{\emph{{{c['family']}}}}} \\")
            last_family = c["family"]
        rows_tex.append(
            f"{c['display']} & {c['data_display']} & {c['n']} & {c['n_re']} & "
            f"{100*c['unparsed_rate']:.1f}\\% & "
            f"{ci_text(c['recall'], c['ci']['recall'])} & "
            f"{ci_text(c['false_alarm'], c['ci']['false_alarm'])} & "
            f"{ci_text(c['f1'], c['ci']['f1'])} & "
            f"{c['parsed_only_f1']:.3f} " + r"\\")

    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.7pt}
\renewcommand{\arraystretch}{0.93}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr}
\toprule
Model & Data & $n$ & RE & Unparsed & Recall [95\% CI] &
FA [95\% CI] & RE F1 [95\% CI] & Parsed F1 \\
\midrule
""" + "\n".join(rows_tex) + r"""
\bottomrule
\end{tabular*}
\caption{Support, unresolved parsing, and categorical uncertainty for all 30
Qwen/Llama cells.  Intervals use 10,000 group-cluster bootstrap draws
(problems, or contests on Codeforces).  Unparsed outputs count as errors in
the main metric; Parsed F1 recomputes RE F1 only among successfully parsed rows.
FA is $P(\widehat{\mathrm{RE}}\mid\mathrm{true\ not\ RE})$.}
\label{tab:verbal-uncertainty}
\end{table*}
"""
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"B": B, "seed": SEED, "cells": cells},
                                   indent=2), encoding="utf-8")
    OUT_TEX.write_text(tex, encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_TEX}")


if __name__ == "__main__":
    main()
