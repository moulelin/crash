"""Generate the paper's main table from corrected nested OOF artifacts.

LCB/Codeforces use the isolated corrected-label result tree.  BigCodeBench is
unaffected by the stdio precedence fix and is read from the original result
tree.  The script fails closed if any of the 30 main cells is missing.
"""

import argparse
import json
import os


HERE = os.path.dirname(__file__)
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
DATA = [("lcb", "LiveCodeBench"), ("codeforces", "Codeforces"),
        ("bigcodebench", "BigCodeBench")]
DEFAULT_PAPER = os.path.expandvars("${PAPER_ROOT}")


def load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return json.load(open(path, encoding="utf-8"))


def cell(model, data, args):
    tag = f"{model}__{model}__{data}"
    if data == "bigcodebench":
        nested_dir, probe_dir = args.bcb_nested_dir, args.bcb_probe_dir
    else:
        nested_dir, probe_dir = args.corrected_nested_dir, args.corrected_probe_dir
    nested_path = os.path.join(nested_dir, f"{tag}.last.nested.json")
    probe_path = os.path.join(probe_dir, f"{tag}.last.probe.json")
    nj = load(nested_path)
    n = nj["nested"]
    re = n.get("runtime_error_vs_rest")
    if not re:
        raise ValueError(f"nested RE probabilities missing: {nested_path}")
    if data == "bigcodebench":
        t1 = load(probe_path)["tasks"]["t1"]
        say_macro = t1["verbal"]["macro_f1"]
        say_re = t1["verbal"]["per_class_f1"].get("runtime_error", 0.0)
        support = n.get("class_support") or t1.get("class_dist")
    else:
        # The corrected fixed-layer sensitivity does not require re-running the
        # expensive adaptive probe. Recompute verbal metrics directly on the
        # exact sample IDs present in nested OOF output.
        from sklearn.metrics import f1_score
        oof_path = os.path.join(nested_dir, f"{tag}.last.nested_oof.jsonl")
        ids = [json.loads(line)["sample_id"] for line in open(oof_path, encoding="utf-8")]
        rec_path = os.path.join(args.corrected_record_dir, f"{model}__{data}.records.jsonl")
        recs = {r["sample_id"]: r for r in
                (json.loads(line) for line in open(rec_path, encoding="utf-8"))}
        yy = [recs[i]["true_label"] for i in ids]
        yp = [recs[i].get("predicted_label") or "unknown" for i in ids]
        classes = sorted(set(yy))
        say_macro = float(f1_score(yy, yp, labels=classes, average="macro", zero_division=0))
        say_re = float(f1_score(yy, yp, labels=["runtime_error"], average="macro", zero_division=0))
        support = n.get("class_support")
    return {
        "model": model,
        "data": data,
        "n": nj["n"],
        "know_macro_f1": n["macro_f1"],
        "say_macro_f1": say_macro,
        "probe_re_auc": re["roc_auc"],
        "probe_re_ap": re["average_precision"],
        "re_prevalence": re["prevalence"],
        "tpr_at_fpr_0.05": re["tpr_at_fpr_0.05"],
        "tpr_at_fpr_0.10": re["tpr_at_fpr_0.10"],
        "always_re_f1": re["always_re_f1"],
        "verbal_re_f1": say_re,
        "support": support,
        "nested_path": nested_path,
        "probe_path": probe_path,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corrected-nested-dir", default=os.path.join(
        HERE, "results", "relabel_stdio", "nested"))
    p.add_argument("--corrected-probe-dir", default=os.path.join(
        HERE, "results", "relabel_stdio", "probes"))
    p.add_argument("--corrected-record-dir", default=os.path.join(
        HERE, "results", "relabel_stdio"))
    p.add_argument("--bcb-nested-dir", default=os.path.join(HERE, "results", "nested"))
    p.add_argument("--bcb-probe-dir", default=os.path.join(HERE, "results", "probes"))
    p.add_argument("--out", default=os.path.join(DEFAULT_PAPER, "tables", "tab_main.tex"))
    p.add_argument("--audit-out", default=os.path.join(
        HERE, "results", "paper", "main_table_audit.json"))
    args = p.parse_args()

    cells = [cell(model, data, args) for _, model, _ in MODELS for data, _ in DATA]
    by = {(c["model"], c["data"]): c for c in cells}
    rows, last_family = [], None
    for family, model, display in MODELS:
        if family != last_family:
            if last_family is not None:
                rows.append(r"\midrule")
            rows.append(rf"\multicolumn{{13}}{{l}}{{\emph{{{family}}}}} \\")
            last_family = family
        values = []
        for data, _ in DATA:
            c = by[model, data]
            values.extend([c["know_macro_f1"], c["say_macro_f1"],
                           c["probe_re_auc"], c["verbal_re_f1"]])
        rows.append(display + " & " + " & ".join(f"{v:.3f}" for v in values) + r" \\")

    tex = r"""\begin{table*}[t]
\centering
\footnotesize
\renewcommand{\arraystretch}{0.92}
\setlength{\tabcolsep}{3.6pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l rrrr rrrr rrrr}
\toprule
 & \multicolumn{4}{c}{LiveCodeBench} & \multicolumn{4}{c}{Codeforces} & \multicolumn{4}{c}{BigCodeBench} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}
 & \multicolumn{2}{c}{Outcome F1} & \multicolumn{2}{c}{Crash (RE)} & \multicolumn{2}{c}{Outcome F1} & \multicolumn{2}{c}{Crash (RE)} & \multicolumn{2}{c}{Outcome F1} & \multicolumn{2}{c}{Crash (RE)} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11} \cmidrule(lr){12-13}
Model & Know & Say & Probe AUC & Say F1 & Know & Say & Probe AUC & Say F1 & Know & Say & Probe AUC & Say F1 \\
\midrule
""" + "\n".join(rows) + "\n" + r"""\bottomrule
\end{tabular*}
\caption{Outcome prediction and crash reporting at the pre-answer point. Outcome F1 is macro-F1 over labels supported in each cell. For LCB/Codeforces, Know is a corrected-label sensitivity: we fix each outer fold's layer to that selected by the original fully nested run, refit on corrected outer-training labels, and evaluate untouched corrected outer-test labels. BigCodeBench uses fully nested selection directly. Crash columns separate discrimination from decision: Probe AUC is outer-fold RE-vs-rest AUROC, whereas Say F1 is the default categorical RE F1.}
\label{tab:main}
\end{table*}
"""
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        out.write(tex)
    os.makedirs(os.path.dirname(os.path.abspath(args.audit_out)), exist_ok=True)
    with open(args.audit_out, "w", encoding="utf-8") as out:
        json.dump({"schema_version": 1, "cells": cells}, out, indent=2)
    print(f"wrote {len(cells)} cells -> {args.out}")
    for data, display in DATA:
        cc = [c for c in cells if c["data"] == data]
        def span(key):
            v = [c[key] for c in cc]
            return f"{min(v):.3f}--{max(v):.3f}"
        print(f"{display}: AUC {span('probe_re_auc')}; AP {span('probe_re_ap')}; "
              f"prevalence {span('re_prevalence')}; TPR@5% {span('tpr_at_fpr_0.05')}")


if __name__ == "__main__":
    main()
