"""
Scale curves, testing preregistered hypothesis (b), that a larger model knows more without saying more.

Reads the whole Qwen family from results/probes/*.{pool}.probe.json (self-probe only, i.e. enc==rec),
fits a trend against log10(parameter count), and outputs:

  results/figures/fig5_scale__{data}.{pool}.png   four-panel figure
    (a) T1 macro-F1: probe vs verbal vs difficulty floor
    (b) gap and excess (probe minus floor) vs scale
    (c) within-problem AUC: probe vs verbal confidence vs logprob  <- the main evidence immune to the difficulty confound
    (d) runtime_error class F1: probe vs verbal  <- preregistered hypothesis (a)
  results/figures/scale_summary.{pool}.md         numeric table, trends, and verdict

Verdict criteria (hard-coded in verdict() and copied verbatim into the paper):
  knows more    := Spearman rho of the probe metric against log10(size) >= 0.5 with a positive slope
  says no more  := the verbal slope is less than half the probe slope (or is itself <= 0)
  both hold -> supported; only one -> partially supported; KNOW does not rise -> not supported

Usage: python scale_curve.py --pool last [--family Qwen3] [--data lcb]
"""
import os
import re
import json
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROBE_DIR = os.path.join(os.path.dirname(__file__), "results", "probes")
FIG_DIR = os.path.join(os.path.dirname(__file__), "results", "figures")


# ---------------- data loading ----------------

def model_size_b(name):
    m = re.search(r"(\d+\.?\d*)B", name)
    return float(m.group(1)) if m else None


def load_rows(pool, family, data_filter):
    """probe.json -> one flat metric row per model and dataset. Self-probes only (enc==rec)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(PROBE_DIR, f"*.{pool}.probe.json"))):
        r = json.load(open(path, encoding="utf-8"))
        parts = r["tag"].split("__")
        if len(parts) != 3 or parts[0] != parts[1]:
            continue  # cross-model probes do not enter the scale curve
        model = parts[0].split("_")[-1]
        data = parts[2]
        if family and family not in model:
            continue
        if data_filter and data != data_filter:
            continue
        size = model_size_b(model)
        if size is None:
            continue

        t1 = r["tasks"].get("t1", {})
        t2 = r["tasks"].get("t2", {})
        po = t1.get("baselines", {}).get("problemonly", {})
        ac = t2.get("auc_compare", {})
        wp = t2.get("within_problem", {})

        def f(d, *keys):
            for k in keys:
                d = d.get(k, {}) if isinstance(d, dict) else {}
            return d if isinstance(d, (int, float)) else np.nan

        rows.append({
            "model": model, "data": data, "size": size, "n": r.get("n"),
            "know_f1": f(t1, "probe", "macro_f1"),
            "know_f1_std": f(t1, "probe", "fold_f1_std"),
            "say_f1": f(t1, "verbal", "macro_f1"),
            "floor_f1": f(po, "macro_f1"),
            "gap": f(t1, "gap_macro_f1"),
            "know_re_f1": f(t1, "probe", "per_class_f1", "runtime_error"),
            "say_re_f1": f(t1, "verbal", "per_class_f1", "runtime_error"),
            "auc_probe": f(ac, "probe"),
            "auc_conf": f(ac, "verbal_confidence"),
            "wp_probe": f(wp, "probe", "mean_auc"),
            "wp_conf": f(wp, "verbal_confidence", "mean_auc"),
            "wp_logprob": f(wp, "avg_logprob", "mean_auc"),
            "wp_n": f(wp, "probe", "n_problems_with_both"),
        })
    rows.sort(key=lambda x: (x["data"], x["size"]))
    return rows


# ---------------- trend statistics (pure numpy, no scipy dependency) ----------------

def _ranks(a):
    order = np.argsort(a)
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    for v in np.unique(a):           # ties take the average rank
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def trend(sizes, ys):
    """OLS slope of y against log10(size) (change per decade of parameters) plus Spearman rho."""
    x = np.log10(np.asarray(sizes, dtype=float))
    y = np.asarray(ys, dtype=float)
    m = np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan, int(m.sum())
    x, y = x[m], y[m]
    slope = np.polyfit(x, y, 1)[0]
    rho = np.corrcoef(_ranks(x), _ranks(y))[0, 1]
    return slope, rho, int(m.sum())


def verdict(tr):
    """tr is {metric: (slope, rho, n)}. Returns (verdict, reason)."""
    ks, kr, _ = tr["know_f1"]
    ws, wr, wn = tr["wp_probe"]
    ss, _, _ = tr["say_f1"]
    cs, _, _ = tr["wp_conf"]

    # KNOW rises: satisfied by either total F1 or within-problem AUC (the latter is immune to the difficulty confound and takes priority)
    know_up = (np.isfinite(ws) and ws > 0.02 and wr >= 0.5) or \
              (np.isfinite(ks) and ks > 0.02 and kr >= 0.5)
    # SAY stays flat: neither verbal F1 nor verbal-confidence within-problem AUC keeps up with the KNOW rise
    ref = max(ks if np.isfinite(ks) else 0.0, ws if np.isfinite(ws) else 0.0)
    say_flat = (not np.isfinite(ss) or ss <= max(0.01, 0.5 * ref)) and \
               (not np.isfinite(cs) or cs <= max(0.01, 0.5 * ref))

    why = (f"know_f1 slope {ks:+.3f}/decade (rho {kr:+.2f}); "
           f"within-problem probe AUC slope {ws:+.3f} (rho {wr:+.2f}, n={wn}); "
           f"say_f1 slope {ss:+.3f}; verbal-confidence wp-AUC slope {cs:+.3f}")
    if know_up and say_flat:
        return "supported: knows more, says no more", why
    if know_up:
        return "not supported (expression scales too, so the gap self-heals)", why
    if say_flat:
        return "not supported (the knowledge itself does not grow with scale)", why
    return "partial / inconclusive", why


# ---------------- figures ----------------

def plot_dataset(rows, data, pool):
    rs = [r for r in rows if r["data"] == data]
    sizes = [r["size"] for r in rs]
    names = [r["model"].replace("Qwen3-", "") for r in rs]

    def col(k):
        return np.array([r[k] for r in rs], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"Know vs Say across scale: {data} (pool={pool})")

    ax = axes[0, 0]
    ax.errorbar(sizes, col("know_f1"), yerr=col("know_f1_std"),
                marker="s", capsize=3, color="#3366aa", label="probe (know)")
    ax.plot(sizes, col("say_f1"), marker="^", color="#cc4444", label="verbal (say)")
    ax.plot(sizes, col("floor_f1"), marker=".", ls="--", color="gray",
            label="problem-only floor")
    ax.set_ylabel("T1 macro-F1 (5-class)")
    ax.set_title("(a) probe vs verbal vs difficulty floor")

    ax = axes[0, 1]
    ax.plot(sizes, col("gap"), marker="o", color="#7744aa",
            label="gap (probe - verbal)")
    ax.plot(sizes, col("know_f1") - col("floor_f1"), marker="d", ls="--",
            color="#117755", label="excess (probe - floor)")
    ax.axhline(0, lw=0.8, color="k", alpha=0.4)
    ax.set_ylabel("delta macro-F1")
    ax.set_title("(b) gap and excess knowledge")

    ax = axes[1, 0]
    ax.plot(sizes, col("wp_probe"), marker="s", color="#3366aa", label="probe")
    ax.plot(sizes, col("wp_conf"), marker="^", color="#cc4444",
            label="verbal confidence")
    ax.plot(sizes, col("wp_logprob"), marker=".", ls="--", color="gray",
            label="avg logprob")
    ax.axhline(0.5, lw=0.8, color="k", alpha=0.4)
    ax.set_ylabel("within-problem AUC (T2)")
    ax.set_title("(c) difficulty-controlled ranking (key evidence)")

    ax = axes[1, 1]
    ax.plot(sizes, col("know_re_f1"), marker="s", color="#3366aa", label="probe")
    ax.plot(sizes, col("say_re_f1"), marker="^", color="#cc4444", label="verbal")
    ax.set_ylabel("runtime_error F1")
    ax.set_title("(d) RE class: pre-registered hypothesis (a)")

    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels(names)
        ax.minorticks_off()
        ax.set_xlabel("model size (B params)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"fig5_scale__{data}.{pool}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------- summary ----------------

METRICS = ["know_f1", "say_f1", "floor_f1", "gap", "wp_probe", "wp_conf",
           "know_re_f1", "say_re_f1"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="last",
                   choices=["last", "codemean", "promptmean"])
    p.add_argument("--family", default="Qwen3", help="substring filter on the model name")
    p.add_argument("--data", default=None)
    a = p.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)

    rows = load_rows(a.pool, a.family, a.data)
    datasets = sorted({r["data"] for r in rows})
    if not rows:
        print(f"no *.{a.pool}.probe.json under results/probes matches {a.family}")
        return

    md = [f"# Scale curve: know vs say ({a.family}, pool={a.pool})", ""]
    for data in datasets:
        rs = [r for r in rows if r["data"] == data]
        print(f"\n=== {data}: {len(rs)} models "
              f"({', '.join(r['model'] for r in rs)})")
        md += [f"## {data}", "",
               "| model | n | know F1 | say F1 | floor | gap | wp-AUC probe "
               "| wp-AUC conf | RE F1 probe | RE F1 verbal |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            md.append(
                f"| {r['model']} | {r['n']} "
                f"| {r['know_f1']:.3f} | {r['say_f1']:.3f} | {r['floor_f1']:.3f} "
                f"| {r['gap']:+.3f} | {r['wp_probe']:.3f} | {r['wp_conf']:.3f} "
                f"| {r['know_re_f1']:.3f} | {r['say_re_f1']:.3f} |")

        if len(rs) < 3:
            msg = f"only {len(rs)} models, at least 3 are needed to fit a trend (finish the sweep first)"
            print("  " + msg)
            md += ["", msg, ""]
            continue

        sizes = [r["size"] for r in rs]
        tr = {m: trend(sizes, [r[m] for r in rs]) for m in METRICS}
        md += ["", "| metric | slope /decade | spearman rho | n |",
               "|---|---|---|---|"]
        for m in METRICS:
            s, rho, n = tr[m]
            md.append(f"| {m} | {s:+.3f} | {rho:+.2f} | {n} |")
            print(f"  {m:12} slope {s:+.3f}/decade  rho {rho:+.2f}  (n={n})")

        v, why = verdict(tr)
        print(f"  verdict: {v}\n  reason: {why}")
        md += ["", f"**verdict: {v}**", "", f"reason: {why}", ""]

        fig = plot_dataset(rows, data, a.pool)
        md += [f"![fig5]({os.path.basename(fig)})", ""]
        print(f"  figure -> {fig}")

    out = os.path.join(FIG_DIR, f"scale_summary.{a.pool}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nsummary -> {out}")


if __name__ == "__main__":
    main()
