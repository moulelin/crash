"""
Statistics behind the four red placeholders in the sec:emission text.

Reads results/positions/{tag}.positions.probe.json and {tag}.pofree.json, and reports:
  1. the RE macro-F1 retention of emission over code_last (min-max, all 20 cells)
  2. how many cells have Know AUC > Say AUC, out of 20 (with the counterexamples listed)
  3. unlock: the maximum raw value, and the min-max of the CF unlock
  4. how many cells have CF > global centering, out of 20 (with the counterexamples listed)

Usage: python3 make_emission_stats.py
"""
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
POS = os.path.join(HERE, "results", "positions")

MODELS = [
    ("Qwen/Qwen3-0.6B", "Qwen3-0.6B"), ("Qwen/Qwen3-1.7B", "Qwen3-1.7B"),
    ("Qwen/Qwen3-4B", "Qwen3-4B"), ("Qwen/Qwen3-8B", "Qwen3-8B"),
    ("Qwen/Qwen3-14B", "Qwen3-14B"), ("Qwen/Qwen3-32B", "Qwen3-32B"),
    ("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B"),
    ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B"),
    ("meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B"),
]
DATA = ["lcb", "codeforces"]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ratios, ks, cf_wins, unlocks, raws = [], [], [], [], []
    missing = []
    for m, disp in MODELS:
        mt = m.replace("/", "_")
        for d in DATA:
            tag = f"{mt}__{mt}__{d}"
            pp = load(f"{POS}/{tag}.positions.probe.json")
            pf = load(f"{POS}/{tag}.pofree.json")
            cell = f"{disp}/{d}"
            if not pp:
                missing.append(cell + "(pos)")
            else:
                re = pp["tasks"]["re"]
                by = {n: x["macro_f1"] for n, x in zip(pp["positions"], re["pos_metrics"])}
                ratios.append((by["ans_pre_label"] / by["code_last"], cell))
                ske = re["say_know_at_emission"]
                ks.append((ske["probe_auc"], ske["say_logit_auc"], cell))
            if not pf:
                missing.append(cell + "(pofree)")
            else:
                u = pf["unlock_f1"]
                raws.append((u["raw"], cell))
                unlocks.append((u["content_free_per_problem"], cell))
                cf_wins.append((u["content_free_per_problem"], u["global_centering"], cell))

    if missing:
        print(f"missing {len(missing)}: {missing}")
    if ratios:
        lo, hi = min(ratios), max(ratios)
        print(f"\n1. emission/code_last retention ({len(ratios)} cells): "
              f"{lo[0]:.2f} ({lo[1]}) to {hi[0]:.2f} ({hi[1]})")
    if ks:
        w = sum(1 for k, s, _ in ks if k > s)
        print(f"2. Know>Say: {w}/{len(ks)}; counterexamples: "
              f"{[(c, round(k,3), round(s,3)) for k, s, c in ks if k <= s]}")
    if raws:
        print(f"3. raw max {max(raws)[0]:.3f} ({max(raws)[1]}); "
              f"CF unlock range {min(unlocks)[0]:.3f} ({min(unlocks)[1]}) to "
              f"{max(unlocks)[0]:.3f} ({max(unlocks)[1]})")
        big = sorted(unlocks, reverse=True)[:5]
        print(f"   CF top5: {[(c, round(v,3)) for v, c in big]}")
    if cf_wins:
        w = sum(1 for cf, ctr, _ in cf_wins if cf > ctr)
        print(f"4. CF>ctr: {w}/{len(cf_wins)}; counterexamples: "
              f"{[(c, round(cf,3), round(ct,3)) for cf, ct, c in cf_wins if cf <= ct]}")


if __name__ == "__main__":
    main()
