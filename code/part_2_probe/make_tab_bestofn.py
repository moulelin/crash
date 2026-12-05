"""Render the reproducible exact-tie best-of-n JSON as the paper table."""

import argparse
import json
import os

from bestofn_exact import BENCHMARKS, MODELS


DISPLAY = {
    "Qwen_Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen_Qwen3-1.7B": "Qwen3-1.7B",
    "Qwen_Qwen3-4B": "Qwen3-4B",
    "Qwen_Qwen3-8B": "Qwen3-8B",
    "Qwen_Qwen3-14B": "Qwen3-14B",
    "Qwen_Qwen3-32B": "Qwen3-32B",
    "meta-llama_Llama-3.2-1B-Instruct": "Llama-3.2-1B",
    "meta-llama_Llama-3.2-3B-Instruct": "Llama-3.2-3B",
    "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B",
}
HERE = os.path.dirname(__file__)
DEFAULT_JSON = os.path.join(HERE, "results", "bon", "bestofn_exact.json")
DEFAULT_TEX = os.path.expandvars("${PAPER_ROOT}/tables/tab_bon_merged.tex")


def score(value, best):
    body = f"{100 * value:.1f}"
    return rf"\textbf{{{body}}}" if abs(value - best) <= 1e-12 else body


def delta_cell(comp):
    lo, hi = comp["ci95"]
    return (rf"${100 * comp['delta']:+.1f}$\,"
            rf"{{\scriptsize $[{100 * lo:+.1f},{100 * hi:+.1f}]$}}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=DEFAULT_JSON)
    p.add_argument(
        "--clustered-json",
        help="optional rq_bon_vs_random.py output for dependence-aware pooled CIs")
    p.add_argument("--out", default=DEFAULT_TEX)
    a = p.parse_args()
    result = json.load(open(a.json, encoding="utf-8"))
    clustered = (json.load(open(a.clustered_json, encoding="utf-8"))
                 if a.clustered_json else None)
    cells = {(c["model"], c["benchmark"]): c for c in result["cells"]}
    clustered_cells = ({
        (c["model"], c["benchmark"]): c for c in clustered["cells"]
    } if clustered else {})
    expected = {(m, d) for m in MODELS for d in BENCHMARKS}
    if set(cells) != expected:
        raise ValueError(f"expected {len(expected)} cells, found {len(cells)}")

    rows = []
    for mi, model in enumerate(MODELS):
        fields = [DISPLAY[model]]
        for data in BENCHMARKS:
            cell = cells[model, data]
            values = cell["pass_at_1"]
            best = max(values[k] for k in ("random", "verbal", "logprob", "probe"))
            fields.extend(score(values[k], best)
                          for k in ("random", "verbal", "logprob", "probe"))
            fields.append(f"{100 * values['oracle']:.1f}")
            comparison_cell = clustered_cells.get((model, data), cell)
            fields.append(delta_cell(
                comparison_cell["comparisons"]["probe_minus_verbal"]))
        rows.append(" & ".join(fields) + r" \\")
        if mi == 5:
            rows.append(r"\midrule")

    if clustered:
        pv = clustered["pooled"]["probe_minus_verbal"]["benchmark_clustered"]
        pl = clustered["pooled"]["probe_minus_logprob"]["benchmark_clustered"]
        pr = clustered["pooled"]["probe_minus_random"]["benchmark_clustered"]
        independent = clustered["pooled"]["probe_minus_verbal"]["independent"]
        wtl = independent
    else:
        pv = result["pooled"]["probe_minus_verbal"]
        pl = result["pooled"]["probe_minus_logprob"]
        pr = None
        wtl = pv["wins_ties_losses"]
    pv_ci, pl_ci = pv["ci95"], pl["ci95"]
    caption = (
        "Best-of-five pass@1 (points, $\\times100$) for problems with at least two "
        "retained candidates. The pass/fail readout reuses each outer fold's nested five-way "
        "layer; test rows select neither layer nor weights. Ties use exact uniform "
        "expectation; bold marks the best zero-execution selector. $\\Delta$ is "
        "Probe$-$Verbal with a paired 10{,}000-resample cluster-bootstrap 95\\% "
        "interval. Resampling uses problems on LiveCodeBench and whole contests on "
        "Codeforces; pooled intervals share each benchmark's cluster draw across all "
        "models. With cells equally weighted, Probe leads "
        f"Verbal by ${100*pv['delta']:+.1f}$ "
        f"$[{100*pv_ci[0]:+.1f},{100*pv_ci[1]:+.1f}]$ points "
        f"(W/T/L={wtl['wins']}/{wtl['ties']}/{wtl['losses']}) and log-probability "
        f"by ${100*pl['delta']:+.1f}$ "
        f"$[{100*pl_ci[0]:+.1f},{100*pl_ci[1]:+.1f}]$."
    )
    if pr:
        pr_ci = pr["ci95"]
        caption += (
            f" Against random selection the difference is ${100*pr['delta']:+.1f}$ "
            f"$[{100*pr_ci[0]:+.1f},{100*pr_ci[1]:+.1f}]$ points.")
    tex = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{0.95}
\begin{tabular}{l rrrrr c rrrrr c}
\toprule
 & \multicolumn{6}{c}{LiveCodeBench} & \multicolumn{6}{c}{Codeforces} \\
\cmidrule(lr){2-7} \cmidrule(lr){8-13}
Model & Rand & Verbal & LP & Probe & Oracle & $\Delta$ & Rand & Verbal & LP & Probe & Oracle & $\Delta$ \\
\midrule
""" + "\n".join(rows) + "\n" + r"""\bottomrule
\end{tabular}
\caption{""" + caption + r"""}
\label{tab:bestofn}
\end{table*}
"""
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        out.write(tex)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
