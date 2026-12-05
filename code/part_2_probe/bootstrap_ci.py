"""
Cluster bootstrap confidence intervals: attach a 95% CI to every headline number in the paper.

Whole clusters are resampled by group (same problem or same contest), B times with replacement, so correlations
among samples of one problem do not squeeze the intervals artificially narrow. Coverage:
  - verbal side (records): 5-class macro F1, RE F1, WA F1
  - probe side (oof_t1):   RE-vs-rest AUC of p_runtime_error
    (the oof file stores only the RE probability and the argmax class cannot be recovered, so a probe F1 CI would need retraining;
     only the AUC CI is given here, while the F1 point estimate still comes from probe.json)

Pure CPU, minutes. Artifacts:
  results/ci/ci_summary.json  plus a table on stdout that can be copied straight into the paper

Usage:
  python3 bootstrap_ci.py                 # sweep everything under results/records and results/probes
  python3 bootstrap_ci.py --pattern Qwen  # only tags containing Qwen
"""
import os
import sys
import json
import glob
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR  # noqa: E402  group_key

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "results", "ci")
LABELS = ["passed", "compile_error", "runtime_error", "wrong_answer", "timeout"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def per_class_f1(true, pred):
    import sklearn.metrics as SM
    f1s = SM.f1_score(true, pred, labels=LABELS, average=None, zero_division=0)
    return {lab: float(f) for lab, f in zip(LABELS, f1s)}, float(np.mean(f1s))


def cluster_bootstrap(groups, stat_fn, B, seed):
    """groups: {gid: [row, ...]}; stat_fn(list_of_rows) -> dict of floats."""
    gids = sorted(groups)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(B):
        pick = rng.choice(len(gids), size=len(gids), replace=True)
        rows = [r for i in pick for r in groups[gids[i]]]
        stats.append(stat_fn(rows))
    keys = stats[0].keys()
    return {k: {"lo": float(np.percentile([s[k] for s in stats], 2.5)),
                "hi": float(np.percentile([s[k] for s in stats], 97.5))}
            for k in keys}


def verbal_ci(rec_path, B, seed):
    recs = [r for r in load_jsonl(rec_path) if not r.get("truncated")]
    if not recs:
        return None
    groups = {}
    for r in recs:
        gid = r.get("group") or PR.group_key(
            r.get("problem_id") or r["sample_id"].split("#s")[0],
            r.get("source", ""))
        groups.setdefault(gid, []).append(r)

    def stat(rows):
        t = [r["true_label"] for r in rows]
        p = [r.get("predicted_label") or "unparsed" for r in rows]
        per, macro = per_class_f1(t, p)
        return {"verbal_macro_f1": macro, "verbal_re_f1": per["runtime_error"],
                "verbal_wa_f1": per["wrong_answer"]}

    point = stat(recs)
    ci = cluster_bootstrap(groups, stat, B, seed)
    return {"n": len(recs), "n_groups": len(groups), "point": point, "ci": ci}


def probe_ci(oof_path, rec_path, B, seed):
    """oof_t1: sample_id plus p_runtime_error -> the CI of the RE-vs-rest AUC."""
    import sklearn.metrics as SM
    truth = {r["sample_id"]: r for r in load_jsonl(rec_path)}
    rows = []
    for o in load_jsonl(oof_path):
        r = truth.get(o["sample_id"])
        if r is None or r.get("truncated"):
            continue
        gid = r.get("group") or PR.group_key(
            r.get("problem_id") or r["sample_id"].split("#s")[0],
            r.get("source", ""))
        rows.append({"g": gid, "y": int(r["true_label"] == "runtime_error"),
                     "p": float(o["p_runtime_error"])})
    if not rows or len({r["y"] for r in rows}) < 2:
        return None
    groups = {}
    for r in rows:
        groups.setdefault(r["g"], []).append(r)

    def stat(rr):
        y = [r["y"] for r in rr]
        p = [r["p"] for r in rr]
        if len(set(y)) < 2:
            return {"probe_re_auc": float("nan")}
        return {"probe_re_auc": float(SM.roc_auc_score(y, p))}

    point = stat(rows)
    ci = cluster_bootstrap(groups, stat, B, seed)
    return {"n": len(rows), "n_groups": len(groups), "point": point, "ci": ci}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", default="", help="only tags containing this substring")
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--pool", default="last")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {}

    for rec_path in sorted(glob.glob(
            os.path.join(HERE, "results", "records", "*.records.jsonl"))):
        stem = os.path.basename(rec_path).replace(".records.jsonl", "")
        if a.pattern and a.pattern not in stem:
            continue
        try:
            v = verbal_ci(rec_path, a.B, a.seed)
        except Exception as e:
            print(f"[!] verbal {stem}: {type(e).__name__} {e}")
            continue
        if not v:
            continue
        entry = {"verbal": v}
        # the matching probe oof (self-code tag = {mt}__{mt}__{data})
        model_part, data_part = stem.rsplit("__", 1)
        oof = os.path.join(HERE, "results", "probes",
                           f"{model_part}__{model_part}__{data_part}."
                           f"{a.pool}.oof_t1.jsonl")
        if os.path.exists(oof):
            try:
                pc = probe_ci(oof, rec_path, a.B, a.seed)
                if pc:
                    entry["probe"] = pc
            except Exception as e:
                print(f"[!] probe {stem}: {type(e).__name__} {e}")
        out[stem] = entry
        vp, vc = v["point"], v["ci"]
        line = (f"{stem:56} RE {vp['verbal_re_f1']:.3f} "
                f"[{vc['verbal_re_f1']['lo']:.3f},{vc['verbal_re_f1']['hi']:.3f}]"
                f"  macro {vp['verbal_macro_f1']:.3f} "
                f"[{vc['verbal_macro_f1']['lo']:.3f},"
                f"{vc['verbal_macro_f1']['hi']:.3f}]")
        if "probe" in entry:
            pp, pcc = entry["probe"]["point"], entry["probe"]["ci"]
            line += (f"  probeAUC {pp['probe_re_auc']:.3f} "
                     f"[{pcc['probe_re_auc']['lo']:.3f},"
                     f"{pcc['probe_re_auc']['hi']:.3f}]")
        print(line)

    path = os.path.join(OUT_DIR, "ci_summary.json")
    json.dump({"B": a.B, "seed": a.seed, "entries": out},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nsummary -> {path}")


if __name__ == "__main__":
    main()
