"""Collect the robustness analyses into paper tables."""

import argparse
import glob
import json
import os

import numpy as np

ORDER = ["Qwen_Qwen3-0.6B", "Qwen_Qwen3-1.7B", "Qwen_Qwen3-4B", "Qwen_Qwen3-8B",
         "Qwen_Qwen3-14B", "Qwen_Qwen3-32B",
         "meta-llama_Llama-3.2-1B-Instruct", "meta-llama_Llama-3.2-3B-Instruct",
         "meta-llama_Llama-3.1-8B-Instruct", "meta-llama_Llama-3.3-70B-Instruct"]
BENCH = ["lcb", "codeforces", "bigcodebench"]


def short(m):
    return m.replace("meta-llama_", "").replace("-Instruct", "").replace("Qwen_", "")


def sort_key(model, bench):
    return (BENCH.index(bench) if bench in BENCH else 9,
            ORDER.index(model) if model in ORDER else 99)


def load_baseline_rows(a):
    """Main sweep plus the floor pass, which writes to its own directory."""
    fs = sorted(glob.glob(os.path.join(a.dir, "baseline_re_auc", "*.re_auc.json")))
    rows = [json.load(open(f)) for f in fs]
    for f in glob.glob(os.path.join(a.dir, "floor_re_auc", "*.re_auc.json")):
        d = json.load(open(f))
        for r in rows:
            if r["model"] == d["model"] and r["data"] == d["data"]:
                r["metrics"].update({k: v for k, v in d["metrics"].items()
                                     if k != "probe"})
                r["paired_vs_probe"].update(d["paired_vs_probe"])
    rows.sort(key=lambda d: sort_key(d["model"], d["data"]))
    return rows


def baselines(a):
    rows = load_baseline_rows(a)
    if not rows:
        return
    keys = ["probe", "surface", "floor", "lenonly", "logprob", "ast", "shuffle"]
    keys = [k for k in keys if any(k in d["metrics"] for d in rows)]

    print("\n### E1  crash-class (RE-vs-rest) AUROC, probe versus every control")
    head = f"{'cell':<30}{'prev':>6}" + "".join(f"{k:>9}" for k in keys)
    print(head + f"{'probe-surface 95% CI':>26}{'probe-floor 95% CI':>24}")
    beats = {k: 0 for k in keys}
    for d in rows:
        m = d["metrics"]
        line = f"{short(d['model'])+'/'+d['data']:<30}{d['prevalence']:6.3f}"
        for k in keys:
            line += f"{m[k]['roc_auc']:9.3f}" if k in m else f"{'--':>9}"
        for k in keys:
            if k != "probe" and k in m and m["probe"]["roc_auc"] > m[k]["roc_auc"]:
                beats[k] += 1
        for ctrl in ("surface", "floor"):
            c = d["paired_vs_probe"].get(ctrl)
            line += (f"  [{c['lo']:+.3f},{c['hi']:+.3f}]" if c else f"{'--':>24}")
        print(line)

    n = len(rows)
    print(f"\nprobe wins over control (of {n} cells): "
          + ", ".join(f"{k} {beats[k]}/{n}" for k in keys if k != "probe"))
    for ctrl in ("surface", "floor", "lenonly"):
        ds = [d["paired_vs_probe"][ctrl] for d in rows
              if d["paired_vs_probe"].get(ctrl)]
        if not ds:
            continue
        pos = sum(1 for x in ds if x["lo"] > 0)
        neg = sum(1 for x in ds if x["hi"] < 0)
        print(f"probe-{ctrl}: mean {np.mean([x['mean'] for x in ds]):+.3f}, "
              f"CI excludes 0 favouring probe in {pos}/{len(ds)}, "
              f"favouring control in {neg}/{len(ds)}")


def center(a):
    fs = sorted(glob.glob(os.path.join(a.dir, "center", "*.center.json")))
    if not fs:
        return
    rows = []
    for f in fs:
        d = json.load(open(f))
        parts = d["tag"].split("__")
        rows.append((parts[0], parts[-1], d))
    rows.sort(key=lambda r: sort_key(r[0], r[1]))

    print("\n### E2  what the code-masked prior actually contributes (crash F1)")
    print(f"{'cell':<30}{'prev':>6}{'raw':>7}{'ctr':>7}{'cf':>7}{'cf_const':>9}"
          f"{'prev*':>7}{'cf prec':>9}{'cf FA':>7}   cf-cf_const 95% CI")
    for m, b, d in rows:
        v = d["variants"]
        p = d["paired"]["cf-cf_const"]
        print(f"{short(m)+'/'+b:<30}{d['prevalence']:6.3f}{v['raw']['f1']:7.3f}"
              f"{v['ctr']['f1']:7.3f}{v['cf']['f1']:7.3f}{v['cf_const']['f1']:9.3f}"
              f"{v['prev']['f1']:7.3f}{v['cf']['precision']:9.3f}"
              f"{v['cf']['false_alarm']:7.3f}   [{p['lo']:+.3f},{p['hi']:+.3f}]")

    g = lambda k: np.array([d["variants"][k]["f1"] for _, _, d in rows])
    cf, cc, ct, pv = g("cf"), g("cf_const"), g("ctr"), g("prev")
    n = len(rows)
    print(f"\nmean F1  raw={g('raw').mean():.3f}  ctr={ct.mean():.3f}  "
          f"cf={cf.mean():.3f}  cf_const={cc.mean():.3f}  prev*={pv.mean():.3f}")
    print(f"cf beats cf_const in {(cf > cc).sum()}/{n} cells, "
          f"cf beats prev* in {(cf > pv).sum()}/{n}")
    lo = [d["paired"]["cf-cf_const"] for _, _, d in rows]
    print(f"cf-cf_const: CI excludes 0 favouring cf in "
          f"{sum(1 for x in lo if x['lo'] > 0)}/{n}, favouring cf_const in "
          f"{sum(1 for x in lo if x['hi'] < 0)}/{n}")
    sd = np.array([np.mean(d["offset_problem_sd"]) for _, _, d in rows])
    mag = np.array([np.mean(np.abs(d["offset_const"])) for _, _, d in rows])
    print(f"per-problem SD of the code-masked offset is {np.mean(sd / mag):.1%} "
          f"of its mean magnitude (median {np.median(sd / mag):.1%})")


def positions(a):
    fs = sorted(glob.glob(os.path.join(a.dir, "positions_nested",
                                       "*.pos_nested.json")))
    if not fs:
        return
    rows = []
    for f in fs:
        d = json.load(open(f))
        parts = d["tag"].split("__")
        rows.append((parts[0], parts[-1], d))
    rows.sort(key=lambda r: sort_key(r[0], r[1]))

    print("\n### E5  emission-position crash AUROC, nested versus adaptive layers")
    pos = ["code_last", "prompt_last", "ans_pre_label"]
    print(f"{'cell':<30}" + "".join(f"{p[:9]+' nest':>16}{'adapt':>8}" for p in pos))
    opt = {p: [] for p in pos}
    for m, b, d in rows:
        line = f"{short(m)+'/'+b:<30}"
        for p in pos:
            v = d["positions"].get(p)
            if v:
                line += f"{v['nested_auc']:16.3f}{v['adaptive_auc']:8.3f}"
                opt[p].append(v["optimism"])
            else:
                line += f"{'--':>16}{'--':>8}"
        print(line)
    print("\nmean adaptive-minus-nested optimism: "
          + ", ".join(f"{p} {np.mean(v):+.3f}" for p, v in opt.items() if v))


def subtype(a):
    path = os.path.join(a.dir, "subtype_confusion.json")
    if not os.path.exists(path):
        return
    rows = [r for r in json.load(open(path))
            if r["cell"].split("__")[0] in ORDER]
    rows.sort(key=lambda r: sort_key(*r["cell"].split("__")))
    print("\n### E4  the verbal channel detects failure but cannot name the subtype")
    print(f"{'cell':<30}{'fail F1':>9}{'fail rec':>10}{'crash->fail':>13}"
          f"{'crash->named':>14}{'RE|WA acc':>11}{'majority':>10}")
    for r in rows:
        b, s, w = r["binary"], r["said_fail"], r["within_fail_re_vs_wa"]
        print(f"{short(r['cell'].split('__')[0])+'/'+r['cell'].split('__')[1]:<30}"
              f"{b['fail_f1']:9.3f}{b['fail_recall']:10.3f}"
              f"{s['crash_called_failure_rate'] or 0:13.3f}"
              f"{s['crash_named_rate'] or 0:14.3f}"
              f"{w['accuracy'] or 0:11.3f}{w['majority_rate'] or 0:10.3f}")
    beat = [r for r in rows if (r["within_fail_re_vs_wa"]["accuracy"] or 0)
            > (r["within_fail_re_vs_wa"]["majority_rate"] or 0)]
    print(f"\ncells where verbal RE-vs-WA beats the always-WA majority rate: "
          f"{len(beat)}/{len(rows)}")


TEX_DIR = os.path.expandvars("${PAPER_ROOT}/tables")

FAMILY_SPLIT = "meta-llama_Llama-3.2-1B-Instruct"


def _tex_rows(rows, key_model, key_bench, fmt):
    """Emit body lines with a family separator, in the paper's model order."""
    out = []
    for i, r in enumerate(sorted(rows, key=lambda r: sort_key(
            key_model(r), key_bench(r)))):
        if key_model(r) == FAMILY_SPLIT and i:
            out.append(r"\addlinespace")
        out.append(fmt(r))
    return out


def tex_center(a):
    fs = sorted(glob.glob(os.path.join(a.dir, "center", "*.center.json")))
    if not fs:
        return
    rows = []
    for f in fs:
        d = json.load(open(f))
        parts = d["tag"].split("__")
        rows.append({"model": parts[0], "bench": parts[-1], "d": d})

    def line(r):
        d, v = r["d"], r["d"]["variants"]
        p = d["paired"]["cf-cf_const"]
        b = {"lcb": "LCB", "codeforces": "CF"}.get(r["bench"], r["bench"])
        return (f"{short(r['model'])} & {b} & {d['prevalence']:.3f} & "
                f"{v['raw']['f1']:.3f} & {v['ctr']['f1']:.3f} & "
                f"{v['cf']['f1']:.3f} & {v['cf_const']['f1']:.3f} & "
                f"{v['prev']['f1']:.3f} & {v['cf']['precision']:.3f} & "
                f"{v['cf']['false_alarm']:.3f} & "
                f"$[{p['lo']:+.3f},{p['hi']:+.3f}]$ \\\\")

    body = "\n".join(_tex_rows(rows, lambda r: r["model"],
                               lambda r: r["bench"], line))
    tex = r"""% Generated by rq_summarize.py --tex.
% Source: results/robustness/center/*.center.json (rq_center_ablation.py).
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ll r rrrrr rr l}
\toprule
Model & Data & RE rate & raw & $+$ctr & $+$CF & $+$CF$_{\mathrm{const}}$ & $+$base & CF prec. & CF FA & CF $-$ CF$_{\mathrm{const}}$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{What the code-masked prior contributes at the forced label position (crash \texttt{RE} F1).
$+$ctr subtracts a fold-external constant logit mean; $+$CF subtracts the per-problem code-masked prior of Eq.~\ref{eq:center};
$+$CF$_{\mathrm{const}}$ subtracts that same prior after replacing it with its column mean, which removes every per-problem bit while keeping its magnitude;
$+$base adds one scalar to the \texttt{RE} logit so the predicted crash count matches the training base rate, using no representation at all.
The last column is a paired group-cluster bootstrap 95\% interval (problems, or contests on Codeforces).
Per-problem conditioning buys nothing that a constant does not, and the base-rate shift is on average the strongest of the four.}
\label{tab:center_ablation}
\end{table*}
"""
    path = os.path.join(a.tex_dir, "tab_center_ablation.tex")
    open(path, "w").write(tex)
    print(f"wrote {path}")


def tex_subtype(a):
    path_in = os.path.join(a.dir, "subtype_confusion.json")
    if not os.path.exists(path_in):
        return
    rows = [{"cell": r["cell"], "model": r["cell"].split("__")[0],
             "bench": r["cell"].split("__")[1], "r": r}
            for r in json.load(open(path_in))
            if r["cell"].split("__")[0] in ORDER]

    def line(x):
        r = x["r"]
        b, s, w = r["binary"], r["said_fail"], r["within_fail_re_vs_wa"]
        bn = {"lcb": "LCB", "codeforces": "CF",
              "bigcodebench": "BCB"}.get(x["bench"], x["bench"])
        acc = "--" if w["accuracy"] is None else f"{w['accuracy']:.3f}"
        maj = "--" if w["majority_rate"] is None else f"{w['majority_rate']:.3f}"
        return (f"{short(x['model'])} & {bn} & {b['fail_f1']:.3f} & "
                f"{b['fail_recall']:.3f} & "
                f"{s['crash_called_failure_rate'] or 0:.3f} & "
                f"{s['crash_named_rate'] or 0:.3f} & "
                f"{w['n']} & {acc} & {maj} \\\\")

    body = "\n".join(_tex_rows(rows, lambda r: r["model"],
                               lambda r: r["bench"], line))
    tex = r"""% Generated by rq_summarize.py --tex.
% Source: results/robustness/subtype_confusion.json (rq_subtype_confusion.py).
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{ll rr rr rrr}
\toprule
 & & \multicolumn{2}{c}{Collapsed pass/fail} & \multicolumn{2}{c}{Of true crashes} & \multicolumn{3}{c}{\texttt{RE} vs \texttt{WA}} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-9}
Model & Data & fail F1 & fail recall & called a failure & named \texttt{RE} & $n$ & verbal acc. & always-\texttt{WA} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Failure detection versus subtype naming.
On LCB and Codeforces, Qwen3 checkpoints at 4B and above reach 0.87--0.96 collapsed failure F1 and call 0.79--1.00 of true crashes some kind of failure, while naming \texttt{runtime\_error} for at most 0.192 of them.
The last three columns restrict evaluation to true \texttt{RE}/\texttt{WA} items that the model also labelled \texttt{RE} or \texttt{WA}; verbal accuracy exceeds the always-\texttt{WA} rate in only 4/30 cells, in three cases by less than 0.01 and in the fourth on $n=23$.
Thus the runtime-error gap denotes subtype-report failure, not universal pass/fail blindness; the smallest checkpoints often under-report failure itself.}
\label{tab:subtype}
\end{table*}
"""
    path = os.path.join(a.tex_dir, "tab_subtype.tex")
    open(path, "w").write(tex)
    print(f"wrote {path}")


def tex_baselines(a):
    rows = load_baseline_rows(a)
    if not rows:
        return

    def line(d):
        m = d["metrics"]
        b = {"lcb": "LCB", "codeforces": "CF",
             "bigcodebench": "BCB"}.get(d["data"], d["data"])
        g = lambda k: f"{m[k]['roc_auc']:.3f}" if k in m else "--"
        s = d["paired_vs_probe"].get("surface")
        fl = d["paired_vs_probe"].get("floor")
        ci = lambda c: f"$[{c['lo']:+.3f},{c['hi']:+.3f}]$" if c else "--"
        return (f"{short(d['model'])} & {b} & {d['prevalence']:.3f} & "
                + " & ".join(g(k) for k in
                             ["probe", "surface", "floor", "lenonly",
                              "logprob", "ast", "shuffle"])
                + f" & {ci(s)} & {ci(fl)} \\\\")

    body = "\n".join(_tex_rows(rows, lambda r: r["model"],
                               lambda r: r["data"], line))
    tex = r"""% Generated by rq_summarize.py --tex.
% Source: results/robustness/{baseline,floor}_re_auc/*.re_auc.json.
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{ll r rrrrrrr ll}
\toprule
 & & & \multicolumn{7}{c}{Crash (\texttt{RE}-vs-rest) AUROC} & \multicolumn{2}{c}{Paired difference} \\
\cmidrule(lr){4-10} \cmidrule(lr){11-12}
Model & Data & RE rate & Probe & Surface & Floor & Length & LP & AST & Shuffle & Probe $-$ Surface & Probe $-$ Floor \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{The controls of Table~\ref{tab:baselines} scored on the metric the paper actually reports.
Surface is fold-local TF--IDF code tokens plus length, Floor the problem-only hidden-state probe read at the same fold layer, Length the two size features alone, LP mean generation log-probability, AST a parse check, and Shuffle the permuted-label probe.
All controls share the outer folds that produced the probe column, and the last two columns are paired group-cluster bootstrap 95\% intervals (problems, or contests on Codeforces).}
\label{tab:re_baselines}
\end{table*}
"""
    path = os.path.join(a.tex_dir, "tab_re_baselines.tex")
    open(path, "w").write(tex)
    print(f"wrote {path}")


def bon(a):
    path = os.path.join(a.dir, "bon_vs_random_all3.json")
    if not os.path.exists(path):
        path = os.path.join(a.dir, "bon_vs_random.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    print(f"\n### E3  best-of-n against random selection, not only against verbal"
          f"\n(source {os.path.basename(path)}, {d['n_cells']} cells)")
    print(f"{'cell':<30}{'Rand':>7}{'Verb':>7}{'LP':>7}{'Probe':>7}{'Oracle':>8}"
          f"{'P-Rand':>9}{'95% CI':>18}")
    rows = sorted(d["cells"], key=lambda r: sort_key(r["model"], r["benchmark"]))
    for r in rows:
        p1, c = r["pass_at_1"], r["comparisons"]["probe_minus_random"]
        print(f"{short(r['model'])+'/'+r['benchmark']:<30}"
              f"{100*p1['random']:7.1f}{100*p1['verbal']:7.1f}"
              f"{100*p1['logprob']:7.1f}{100*p1['probe']:7.1f}"
              f"{100*p1['oracle']:8.1f}{100*c['delta']:+9.2f}"
              f"  [{100*c['ci95'][0]:+.2f},{100*c['ci95'][1]:+.2f}]")
    print("\npooled (pass@1 points x100)")
    for k, v in d["pooled"].items():
        i, cl = v["independent"], v["benchmark_clustered"]
        print(f"  {k:<24} indep {100*i['delta']:+.2f} "
              f"[{100*i['ci95'][0]:+.2f},{100*i['ci95'][1]:+.2f}] "
              f"W/T/L={i['wins']}/{i['ties']}/{i['losses']}   clustered "
              f"{100*cl['delta']:+.2f} [{100*cl['ci95'][0]:+.2f},"
              f"{100*cl['ci95'][1]:+.2f}]")
    return d


def tex_bon(a):
    path = os.path.join(a.dir, "bon_vs_random_all3.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    rows = [{"model": c["model"], "bench": c["benchmark"], "c": c}
            for c in d["cells"]]

    def line(x):
        c = x["c"]
        p1 = c["pass_at_1"]
        dr = c["comparisons"]["probe_minus_random"]
        dv = c["comparisons"]["probe_minus_verbal"]
        b = {"lcb": "LCB", "codeforces": "CF",
             "bigcodebench": "BCB"}.get(x["bench"], x["bench"])
        return (f"{short(x['model'])} & {b} & {100*p1['random']:.1f} & "
                f"{100*p1['verbal']:.1f} & {100*p1['logprob']:.1f} & "
                f"{100*p1['probe']:.1f} & {100*p1['oracle']:.1f} & "
                f"${100*dr['delta']:+.1f}$\\,{{\\scriptsize $[{100*dr['ci95'][0]:+.1f},"
                f"{100*dr['ci95'][1]:+.1f}]$}} & "
                f"${100*dv['delta']:+.1f}$\\,{{\\scriptsize $[{100*dv['ci95'][0]:+.1f},"
                f"{100*dv['ci95'][1]:+.1f}]$}} \\\\")

    body = "\n".join(_tex_rows(rows, lambda r: r["model"],
                               lambda r: r["bench"], line))
    pr = d["pooled"]["probe_minus_random"]["independent"]
    pv = d["pooled"]["probe_minus_verbal"]["independent"]
    tex = r"""% Generated by rq_summarize.py --tex.
% Source: results/robustness/bon_vs_random_all3.json (rq_bon_vs_random.py).
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ll rrrrr ll}
\toprule
Model & Data & Rand & Verbal & LP & Probe & Oracle & Probe $-$ Rand & Probe $-$ Verbal \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Best-of-five pass@1 (points, $\times100$) over all three benchmarks, with random selection as the reference.
Random is the right baseline for a selector; verbal confidence is itself close to it, so a gain over verbal alone does not establish selection value.
Intervals are paired 10{,}000-resample problem bootstraps.
With cells equally weighted, Probe leads random by $""" + f"{100*pr['delta']:+.1f}$ $[{100*pr['ci95'][0]:+.1f},{100*pr['ci95'][1]:+.1f}]$ (W/T/L={pr['wins']}/{pr['ties']}/{pr['losses']}) and verbal by ${100*pv['delta']:+.1f}$ $[{100*pv['ci95'][0]:+.1f},{100*pv['ci95'][1]:+.1f}]$." + r"""}
\label{tab:bon_random}
\end{table*}
"""
    out = os.path.join(a.tex_dir, "tab_bon_random.tex")
    open(out, "w").write(tex)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/robustness")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--tex", action="store_true", help="also write LaTeX tables")
    p.add_argument("--tex-dir", default=TEX_DIR)
    a = p.parse_args()
    todo = {"e1": baselines, "e2": center, "e3": bon,
            "e4": subtype, "e5": positions}
    for k, fn in todo.items():
        if a.only and k not in a.only:
            continue
        fn(a)
    if a.tex:
        os.makedirs(a.tex_dir, exist_ok=True)
        tex_baselines(a)
        tex_center(a)
        tex_subtype(a)
        tex_bon(a)


if __name__ == "__main__":
    main()
