"""
CPU-only reanalysis: read the per-candidate trajectories of budget-alloc and compare the pass@1 of different allocation policies.
Nothing is rerun on GPU. random is averaged over several seeds, and the ordering and threshold can be changed freely.

Policies:
  probe(asc)  candidates the probe flags as fail (p_fail>tau), ascending p_fail (repair the most repairable first) = the main method
  probe(desc) reversed (ablation)
  verbal      candidates the model verbally calls fail, ordered by confidence
  random      invest in everything, in random order (averaged over seeds)
  oracle      the solvable and cheap first (upper bound)

Usage:
  python3 alloc_analyze.py --tag Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb [--rmax 3 --tau 0.5 --seeds 200]
"""
import os
import json
import argparse
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "results", "repair")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--rmax", type=int, default=3)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=200)
    a = p.parse_args()

    pc = json.load(open(os.path.join(OUT, f"{a.tag}.alloc_percand.json"), encoding="utf-8"))
    n = len(pc)
    for x in pc:
        sr = x["solved_round"]
        x["solved"] = sr is not None
        x["exec"] = 1 if sr == 0 else (1 + sr if sr else 1 + a.rmax)
    base = sum(1 for x in pc if x["c0_pass"])
    ceil = sum(1 for x in pc if x["solved"])
    n_crash = sum(1 for x in pc if x.get("true") == "runtime_error")
    idx = list(range(n))

    def metrics(order):
        s, ce = base, 0
        cpts, epts = [s / n], [(0, s / n)]
        for i in order:
            x = pc[i]
            s += (1 if x["solved"] else 0) - (1 if x["c0_pass"] else 0)
            ce += x["exec"]
            cpts.append(s / n); epts.append((ce, s / n))
        return cpts, epts

    def at_count(cpts, K):
        return cpts[min(K, len(cpts) - 1)]

    def at_exec(epts, B):
        best = epts[0][1]
        for e, pp in epts:
            if e <= B:
                best = pp
            else:
                break
        return best

    def conf_key(i):
        c = pc[i].get("conf")
        return c if (c is not None and c >= 0) else 50      # missing or unparsed counts as a neutral 50
    flagged = [i for i in idx if pc[i]["p_fail"] > a.tau]
    pol = {
        # main: candidates the probe flags as fail, ascending p_fail (repair the near-miss and most repairable first)
        "probe(asc)": sorted(flagged, key=lambda i: pc[i]["p_fail"]),
        # ablation: reversed (repair the most fail-like first)
        "probe(desc)": sorted(flagged, key=lambda i: pc[i]["p_fail"], reverse=True),
        # verbal: candidates the model verbally calls fail, same near-miss-first heuristic = ascending confidence (a fair comparison)
        "verbal": sorted([i for i in idx if pc[i].get("verbal") not in (None, "passed")],
                         key=conf_key),
        "oracle": sorted(idx, key=lambda i: (not pc[i]["solved"], pc[i]["exec"])),
    }
    M = {k: metrics(v) for k, v in pol.items()}

    rng = np.random.default_rng(0)
    rc, re_ = [], []
    for _ in range(a.seeds):
        c, e = metrics(list(rng.permutation(n))); rc.append(c); re_.append(e)
    rand_c = lambda K: float(np.mean([at_count(c, K) for c in rc]))
    rand_e = lambda B: float(np.mean([at_exec(e, B) for e in re_]))

    cols = ["probe(asc)", "probe(desc)", "verbal", "random", "oracle"]
    print(f"{a.tag}: n={n} crash={n_crash} base={base/n:.3f} ceiling={ceil/n:.3f} "
          f"(random averaged over {a.seeds} seeds)")
    print("\n== equal-count (repair K candidates) pass@1 ==")
    print("   K  " + "".join(f"{c:>12}" for c in cols))
    for K in sorted(set(int(n * f) for f in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0))):
        v = [at_count(M["probe(asc)"][0], K), at_count(M["probe(desc)"][0], K),
             at_count(M["verbal"][0], K), rand_c(K), at_count(M["oracle"][0], K)]
        print(f"{K:>4}  " + "".join(f"{x:>12.3f}" for x in v))

    Bmax = sum(pc[i]["exec"] for i in idx)      # total executions needed to repair everything
    print("\n== equal execution budget pass@1 ==")
    print("   B  " + "".join(f"{c:>12}" for c in cols))
    for B in sorted(set(int(Bmax * f) for f in (0.2, 0.4, 0.6, 0.8, 1.0))):
        v = [at_exec(M["probe(asc)"][1], B), at_exec(M["probe(desc)"][1], B),
             at_exec(M["verbal"][1], B), rand_e(B), at_exec(M["oracle"][1], B)]
        print(f"{B:>4}  " + "".join(f"{x:>12.3f}" for x in v))

    print("\nReading: probe(asc) should beat random and probe(desc) at every budget; the closer to oracle the better.")
    print("      probe(asc)>random means the probe's p_fail carries a repairability gradient among failing candidates (low = near miss = easy to fix).")


if __name__ == "__main__":
    main()
