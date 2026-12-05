"""
Artifacts: draw the 4 main figures and the baseline table from results/probes/*.probe.json.

  fig1  paired bars of probe against verbal macro-F1 per model (T1, the headline gap)
  fig2  class x model heatmap of the per-class gap (the CE and RE columns should be reddest)
  fig3  probe accuracy layer by layer (the mechanism figure, including the difficulty-floor line)
  fig4  gap against model scale
  table_baselines.md  probe against every baseline

Usage: python plots.py            # sweep everything under results/probes
      python plots.py --pool last --data lcb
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

CLASS_SHORT = {"passed": "PASS", "compile_error": "CE", "runtime_error": "RE",
               "wrong_answer": "WA", "timeout": "TLE"}


def model_size_b(tag):
    m = re.search(r"(\d+\.?\d*)B", tag)
    return float(m.group(1)) if m else None


def short_name(tag):
    """Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb -> Qwen3-8B/lcb"""
    parts = tag.split("__")
    model = parts[0].split("_")[-1]
    data = parts[-1]
    return f"{model}", data


def load_all(pool, data_filter):
    out = []
    for path in sorted(glob.glob(os.path.join(PROBE_DIR, f"*.{pool}.probe.json"))):
        r = json.load(open(path, encoding="utf-8"))
        model, data = short_name(r["tag"])
        if data_filter and data != data_filter:
            continue
        r["_model"], r["_data"] = model, data
        out.append(r)
    return out


def fig1_paired_bars(results, pool):
    for data in sorted({r["_data"] for r in results}):
        rs = [r for r in results if r["_data"] == data and "t1" in r["tasks"]]
        rs.sort(key=lambda r: (model_size_b(r["_model"]) or 0))
        if not rs:
            continue
        names = [r["_model"] for r in rs]
        probe = [r["tasks"]["t1"]["probe"]["macro_f1"] for r in rs]
        verbal = [r["tasks"]["t1"]["verbal"]["macro_f1"] for r in rs]
        x = np.arange(len(rs))
        fig, ax = plt.subplots(figsize=(max(6, len(rs) * 1.3), 4))
        ax.bar(x - 0.2, verbal, 0.4, label="Verbal self-diagnosis", color="#cc4444")
        ax.bar(x + 0.2, probe, 0.4, label="Linear probe (hidden states)", color="#3366aa")
        for i in range(len(rs)):
            ax.annotate(f"+{probe[i]-verbal[i]:.2f}", (x[i], max(probe[i], verbal[i]) + 0.01),
                        ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20)
        ax.set_ylabel("macro-F1 (T1, 5-class)")
        ax.set_title(f"Say-Know Gap: {data}")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"fig1_gap_bars__{data}.{pool}.png"), dpi=200)
        plt.close(fig)


def fig2_heatmap(results, pool):
    for data in sorted({r["_data"] for r in results}):
        rs = [r for r in results if r["_data"] == data and "t1" in r["tasks"]]
        rs.sort(key=lambda r: (model_size_b(r["_model"]) or 0))
        if not rs:
            continue
        classes = rs[0]["tasks"]["t1"]["classes"]
        M = np.array([[r["tasks"]["t1"]["per_class_gap"].get(c, np.nan)
                       for c in classes] for r in rs])
        fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 0.6 * len(rs) + 2))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([CLASS_SHORT.get(c, c) for c in classes])
        ax.set_yticks(range(len(rs)))
        ax.set_yticklabels([r["_model"] for r in rs])
        for i in range(len(rs)):
            for j in range(len(classes)):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"Per-class gap (probe F1 - verbal F1): {data}")
        fig.colorbar(im, shrink=0.8); fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"fig2_gap_heatmap__{data}.{pool}.png"), dpi=200)
        plt.close(fig)


def fig3_layer_curves(results, pool):
    for data in sorted({r["_data"] for r in results}):
        rs = [r for r in results if r["_data"] == data and "t1" in r["tasks"]]
        if not rs:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for r in rs:
            t = r["tasks"]["t1"]
            layers = np.array(r["layers"], dtype=float)
            depth = layers / layers.max()  # normalised depth, so models with different layer counts overlay
            ax.plot(depth, t["layer_macro_f1"], marker=".", label=r["_model"])
            ax.axhline(t["verbal"]["macro_f1"], ls=":", lw=0.8, alpha=0.5)
            po = t.get("baselines", {}).get("problemonly", {})
            if "layer_macro_f1" in po:
                ax.plot(depth, po["layer_macro_f1"], ls="--", lw=0.8, alpha=0.5)
        ax.set_xlabel("normalized layer depth")
        ax.set_ylabel("probe macro-F1 (T1)")
        ax.set_title(f"Layer-wise decodability: {data}\n"
                     "(dotted = verbal, dashed = problem-only difficulty floor)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"fig3_layers__{data}.{pool}.png"), dpi=200)
        plt.close(fig)


def fig4_gap_vs_size(results, pool):
    for data in sorted({r["_data"] for r in results}):
        rs = [r for r in results if r["_data"] == data and "t1" in r["tasks"]
              and model_size_b(r["_model"])]
        rs.sort(key=lambda r: model_size_b(r["_model"]))
        if len(rs) < 2:
            continue
        sizes = [model_size_b(r["_model"]) for r in rs]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(sizes, [r["tasks"]["t1"]["gap_macro_f1"] for r in rs],
                marker="o", label="gap (probe - verbal)")
        ax.plot(sizes, [r["tasks"]["t1"]["probe"]["macro_f1"] for r in rs],
                marker="s", ls="--", alpha=0.6, label="probe")
        ax.plot(sizes, [r["tasks"]["t1"]["verbal"]["macro_f1"] for r in rs],
                marker="^", ls="--", alpha=0.6, label="verbal")
        ax.set_xscale("log"); ax.set_xlabel("model size (B params)")
        ax.set_ylabel("macro-F1 / gap"); ax.set_title(f"Gap vs scale: {data}")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"fig4_gap_vs_size__{data}.{pool}.png"), dpi=200)
        plt.close(fig)


def table_baselines(results, pool):
    lines = ["| model | data | task | probe | verbal | surface | problem-only | "
             "logprob | ast.parse | shuffle |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r["_data"], model_size_b(r["_model"]) or 0)):
        for task, t in r["tasks"].items():
            bl = t.get("baselines", {})
            def g(d, k="macro_f1"):
                v = d.get(k) if isinstance(d, dict) else None
                return f"{v:.3f}" if isinstance(v, (int, float)) else "-"
            lines.append(
                f"| {r['_model']} | {r['_data']} | {task.upper()} "
                f"| **{t['probe']['macro_f1']:.3f}** | {t['verbal']['macro_f1']:.3f} "
                f"| {g(bl.get('surface', {}))} | {g(bl.get('problemonly', {}))} "
                f"| {g(bl.get('logprob', {}))} | {g(bl.get('ast_parse', {}))} "
                f"| {g(bl.get('shuffle', {}))} |")
        if "t2" in r["tasks"] and "auc_compare" in r["tasks"]["t2"]:
            ac = r["tasks"]["t2"]["auc_compare"]
            wp = r["tasks"]["t2"].get("within_problem", {})
            lines.append(
                f"| {r['_model']} | {r['_data']} | T2-AUC "
                f"| **{ac['probe']:.3f}** | conf {ac['verbal_confidence']:.3f} "
                f"| - | within-prob {wp.get('probe', {}).get('mean_auc') or float('nan'):.3f} "
                f"| {ac['avg_logprob']:.3f} | - | - |")
    out = os.path.join(FIG_DIR, f"table_baselines.{pool}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"table -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="last",
                   choices=["last", "codemean", "promptmean"])
    p.add_argument("--data", default=None, help="draw one dataset only (lcb/codeforces)")
    a = p.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    results = load_all(a.pool, a.data)
    if not results:
        print(f"no *.{a.pool}.probe.json under results/probes, run train_probes.py first")
        return
    print(f"loaded {len(results)} probe results")
    fig1_paired_bars(results, a.pool)
    fig2_heatmap(results, a.pool)
    fig3_layer_curves(results, a.pool)
    fig4_gap_vs_size(results, a.pool)
    table_baselines(results, a.pool)
    print(f"figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
