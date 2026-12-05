"""
Part 2 RQ-system: CrashGate probe-triggered repair loop.

Turns the say-know finding into an SE component. A frozen crash probe (zero
executions) triggers and routes code repair. Against verbal self-assessment
triggering (Reflexion style) and execution triggering (oracle), it shows the probe
can repair the crash class without running the code, which the verbal channel
structurally cannot do.

Experimental arms (trigger x feedback):
  trigger : T0 no repair / T1 verbal self-assessment / T2 probe (CrashGate) / T3 execution (oracle upper bound)
  feedback: F0 generic / F1 class-conditioned (hint targeted at the predicted failure class)
rounds R : 1 by default (the main factorial); the multi-round ablation covers T2+F1 only.

Reuses existing artifacts, and only repair generation needs the GPU:
  - initial candidate c0, true labels, verbal labels: results/records/{mt}__{data}.records.jsonl
  - c0 hidden states: features already extracted under HIDDEN_DIR, never re-extracted
  - probe: fitted on the fit-group features and then frozen; the eval group never enters the fit (no leakage)
  - sandbox / data / prompts: part_1/common + prompts.py

Outputs: results/repair/{tag}.repair.json (per-arm metrics, tau sweep, multi-round) and two budget-vs-pass@1 figures

Usage (inside the GPU container):
  python3 repair_loop.py --model Qwen/Qwen3-8B --data lcb --rounds 1
  python3 repair_loop.py --model Qwen/Qwen3-8B --data lcb --rounds 3   # multi-round ablation (T2+F1 only)
  python3 repair_loop.py --model Qwen/Qwen3-8B --data lcb --max-problems 40  # quick smoke test
"""
import os
import re
import sys
import json
import argparse
import random
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR          # noqa: E402
import train_probes as tp     # noqa: E402  reuse load_features
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import diagnose as DG         # noqa: E402  parse_label / DIAGNOSE_PROMPT
import sandbox as SB          # noqa: E402  run_code
import data_loaders as DS     # noqa: E402  test cases for the sandbox

HIDDEN_DIR = os.path.expandvars("${SCRATCH_ROOT}/hidden")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "repair")
REC_DIR = os.path.join(os.path.dirname(__file__), "results", "records")
PROBE_DIR = os.path.join(os.path.dirname(__file__), "results", "probes")
FAIL = ["compile_error", "runtime_error", "wrong_answer", "timeout"]

HINTS = {
    "generic": "Your previous solution is likely incorrect.",
    "compile_error": "Your previous solution likely fails to parse "
        "(SyntaxError / IndentationError). Fix the syntax and indentation.",
    "runtime_error": "Your previous solution is likely to crash at runtime "
        "(e.g. IndexError, KeyError, TypeError, ZeroDivisionError, RecursionError, "
        "or an unhandled edge case). Add the needed bounds / empty / None checks "
        "and handle edge cases.",
    "wrong_answer": "Your previous solution likely produces wrong output on some "
        "tests. Re-check the logic and the exact required output format.",
    "timeout": "Your previous solution is likely too slow and exceeds the time "
        "limit. Use a more efficient algorithm or data structure.",
}

REPAIR_TMPL = """You are an expert competitive programmer. Your previous Python 3 \
solution to the problem below did not pass the hidden tests. {hint}

Write a single, complete, self-contained, corrected Python 3 program:
- Read all input from stdin and write the answer to stdout, matching the exact output format.
- Include needed imports and a proper entry point; it must run as-is.
Output ONLY the final program inside one ```python ... ``` code block.

[Problem]
{problem}

[Your previous solution]
```python
{code}
```
"""

# F2: real execution feedback (traceback / failing case) in the prompt, for the
# execution-in-the-loop repair used by budget-alloc.
REPAIR_F2_TMPL = """You are an expert competitive programmer. Your previous Python 3 \
solution to the problem below FAILED when executed. Here is exactly what happened:

[Execution result]
{err}

Diagnose the cause from this result, then write a single, complete, self-contained, \
corrected Python 3 program:
- Read all input from stdin and write the answer to stdout, matching the exact output format.
- Include needed imports and a proper entry point; it must run as-is.
Output ONLY the final program inside one ```python ... ``` code block.

[Problem]
{problem}

[Your previous solution]
```python
{code}
```
"""


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else (text or "").strip())


# ---------------- GPU: generation + hidden states ----------------
@torch.inference_mode()
def gen_batch(model, tok, texts, max_new, bs, max_len):
    outs = []
    for s in range(0, len(texts), bs):
        bt = texts[s:s + bs]
        enc = tok(bt, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(model.device)
        ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for j in range(len(bt)):
            outs.append(tok.decode(ids[j, enc["input_ids"].shape[1]:],
                                   skip_special_tokens=True))
        print(f"    gen {min(s + bs, len(texts))}/{len(texts)}", end="\r", flush=True)
    print()
    return outs


@torch.inference_mode()
def probe_hidden(model, tok, texts, layer_hs, bs, max_len):
    """Return [N,d], the hidden_states[layer_hs] vector at each prompt's last token."""
    vecs = []
    for s in range(0, len(texts), bs):
        bt = texts[s:s + bs]
        enc = tok(bt, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer_hs]
        vecs.append(hs[:, -1, :].float().cpu().numpy())
    return np.concatenate(vecs, 0)


# ---------------- sandbox (parallel) ----------------
def _sb_one(args):
    code, item = args
    if not code.strip():
        return "compile_error"
    return SB.run_code(code, item)


def sandbox_par(codes, items, workers):
    print(f"    sandbox: running {len(codes)} programs (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sb_one, zip(codes, items), chunksize=4))


def _sbv_one(args):
    code, item = args
    if not code.strip():
        return ("compile_error", "empty code")
    return SB.run_code_verbose(code, item)


def sandbox_verbose_par(codes, items, workers):
    """Same as sandbox_par but returns (label, error detail), for the F2 execution feedback."""
    print(f"    sandbox: running {len(codes)} programs, verbose (workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sbv_one, zip(codes, items), chunksize=4))


def run_budget_alloc(model, tok, clf, classes, pass_idx, cands, id2item, tag, a):
    """Execution-in-the-loop repair with the probe as an execution-budget allocator.
    Per candidate, run verbose to get the real error, rewrite with F2, re-run to verify,
    and stop with keep-best once it truly passes, up to alloc-rounds rounds. Each
    trajectory is computed once per candidate (deterministic greedy). Allocation policies
    (probe/verbal/random/all/none) are then compared by how many problems they solve
    per execution spent."""
    Rmax = a.alloc_rounds
    n = len(cands)
    n_crash = sum(c["true"] == "runtime_error" for c in cands)
    st = [dict(sid=c["sid"], pid=c["pid"], problem=c["problem"], code=c["code"],
               true=c["true"], verbal=c["verbal"], conf=(c["conf"] if c["conf"] is not None else -1),
               p_fail=c["p_fail"], c0_pass=(c["true"] == "passed"),
               solved_round=None, execs=0, err="", last_label=c["true"]) for c in cands]

    # round 0: run verbose to get c0's real error and label (1 execution per candidate)
    res = sandbox_verbose_par([x["code"] for x in st],
                              [id2item[x["pid"]] for x in st], a.sandbox_workers)
    for x, (lab, err) in zip(st, res):
        x["execs"] = 1; x["last_label"] = lab; x["err"] = err
        if lab == "passed":
            x["solved_round"] = 0
    print(f"  alloc R0: already passing in c0 {sum(s['solved_round'] == 0 for s in st)}/{n}")

    # F2 execution-in-the-loop rewrite, halting on verified execution
    for r in range(1, Rmax + 1):
        todo = [x for x in st if x["solved_round"] is None]
        if not todo:
            break
        prompts = [PR.build_chat(tok, REPAIR_F2_TMPL.format(
                      err=(f"Outcome: {x['last_label']}\n{x['err']}")[:1200],
                      problem=x["problem"], code=x["code"])) for x in todo]
        gen = gen_batch(model, tok, prompts, a.max_new_tokens, a.batch_size, a.max_model_len)
        nc = [extract_code(g) for g in gen]
        rr = sandbox_verbose_par(nc, [id2item[x["pid"]] for x in todo], a.sandbox_workers)
        for x, code, (lab, err) in zip(todo, nc, rr):
            x["code"] = code; x["last_label"] = lab; x["err"] = err; x["execs"] += 1
            if lab == "passed":
                x["solved_round"] = r
        print(f"  alloc R{r}: repairing {len(todo)}, cumulative solved "
              f"{sum(s['solved_round'] is not None for s in st)}/{n}")

    # ---- policy = which candidates to invest in and in what order; accumulate a budget (pass@1 vs executions) ----
    def solved(x):
        return x["solved_round"] is not None

    def curve(order):
        base = sum(1 for x in st if x["c0_pass"])      # with no investment c0 is kept, so already-passing count as solved
        cumE, cumS = 0, base
        pts = [(0, cumS / n)]
        for i in order:
            x = st[i]
            cumE += x["execs"]
            cumS += (1 if solved(x) else 0) - (1 if x["c0_pass"] else 0)
            pts.append((cumE, cumS / n))
        return pts

    idx = list(range(n))
    by_pfail = sorted(idx, key=lambda i: st[i]["p_fail"], reverse=True)
    flagged = [i for i in idx if st[i]["p_fail"] > a.tau]
    policies = {
        # probe (main): invest in what the probe flags as fail, ascending p_fail, i.e. repair the near-miss and most repairable first
        "probe": sorted(flagged, key=lambda i: st[i]["p_fail"]),
        # probe_desc (ablation): reversed, repair the most fail-like first, which checks the ordering direction and should be worse
        "probe_desc": sorted(flagged, key=lambda i: st[i]["p_fail"], reverse=True),
        # verbal: invest in what the model verbally calls fail, same near-miss-first heuristic = ascending confidence (fair to probe)
        "verbal": sorted([i for i in idx if st[i]["verbal"] not in (None, "passed")],
                         key=lambda i: (st[i]["conf"] if st[i]["conf"] >= 0 else 50)),
        # all: invest in everything; random: everything in random order
        "all": by_pfail,
        "random": list(np.random.default_rng(a.seed).permutation(n)),
    }
    curves = {k: curve(v) for k, v in policies.items()}
    ceiling = max(curves["all"][-1][1], 1e-9)            # pass@1 ceiling reachable by repairing everything
    base_pass = sum(1 for x in st if x["c0_pass"]) / n

    def exec_to(frac, pts):
        target = frac * ceiling
        for e, p in pts:
            if p >= target:
                return e
        return pts[-1][0]

    # crash-specific: fraction of true crashes solved after repair, over the probe investment set
    inv_probe = set(policies["probe"])
    crash_solved_probe = sum(1 for i in inv_probe
                             if st[i]["true"] == "runtime_error" and solved(st[i]))
    crash_solved_all = sum(1 for x in st if x["true"] == "runtime_error" and solved(x))

    # equal-budget comparison: pass@1 of every policy at the same execution budget
    def at_budget(pol, B):
        best = curves[pol][0][1]
        for e, p in curves[pol]:
            if e <= B:
                best = p
            else:
                break
        return best
    Bmax = curves["all"][-1][0]
    eq_grid = [int(Bmax * f) for f in (0.2, 0.4, 0.6, 0.8, 1.0)]
    eqb = {"budgets": eq_grid,
           **{k: [at_budget(k, B) for B in eq_grid] for k in curves}}

    result = {"tag": tag, "n": n, "n_crash": n_crash, "alloc_rounds": Rmax,
              "tau": a.tau, "base_pass@1": base_pass, "ceiling_all": ceiling,
              "equal_budget": eqb,
              "total_exec": {k: curves[k][-1][0] for k in curves},
              "final_pass@1": {k: curves[k][-1][1] for k in curves},
              "exec_to_90pct_ceiling": {k: exec_to(0.9, curves[k]) for k in curves},
              "exec_to_95pct_ceiling": {k: exec_to(0.95, curves[k]) for k in curves},
              "crash_solved": {"probe_invested": crash_solved_probe,
                               "all": crash_solved_all, "n_crash": n_crash},
              "curves": {k: {"exec": [e for e, _ in v], "pass@1": [p for _, p in v]}
                         for k, v in curves.items()}}
    out = os.path.join(a.out_dir, f"{tag}.budget_alloc.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # diagnostic: solved rate by p_fail quartile among truly failing candidates, testing whether more fail-like means harder to repair (would explain random>probe)
    fails = sorted([x for x in st if not x["c0_pass"]], key=lambda x: x["p_fail"])
    if fails:
        qn = max(1, len(fails) // 4)
        print("  [diagnostic] solved rate of truly failing candidates by p_fail quartile (low->high p_fail):")
        for b in range(4):
            seg = fails[b * qn:(b + 1) * qn] if b < 3 else fails[3 * qn:]
            if seg:
                sr = sum(1 for x in seg if x["solved_round"] is not None) / len(seg)
                print(f"    Q{b+1} p_fail in [{seg[0]['p_fail']:.2f},{seg[-1]['p_fail']:.2f}] "
                      f"n={len(seg)} solved_rate={sr:.3f}")
    json.dump([{"sid": x["sid"], "p_fail": x["p_fail"], "c0_pass": x["c0_pass"],
                "verbal": x["verbal"], "conf": x["conf"], "true": x["true"],
                "solved_round": x["solved_round"], "final_label": x["last_label"]} for x in st],
              open(os.path.join(a.out_dir, f"{tag}.alloc_percand.json"), "w", encoding="utf-8"),
              ensure_ascii=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(a.out_dir, "figs"), exist_ok=True)
        plt.figure(figsize=(6, 4.5))
        for k, mk in [("all", "k-"), ("probe", "b-o"), ("verbal", "r-^"), ("random", "g--")]:
            xs = [e for e, _ in curves[k]]; ys = [p for _, p in curves[k]]
            plt.plot(xs, ys, mk, ms=3, label=k)
        plt.axhline(base_pass, color="gray", ls=":", label="no repair")
        plt.xlabel("sandbox executions spent"); plt.ylabel("pass@1")
        plt.title(f"{tag}\nbudget allocation: pass@1 vs execution")
        plt.legend(fontsize=8); plt.tight_layout()
        figp = os.path.join(a.out_dir, "figs", f"{tag}.budget_alloc.png")
        plt.savefig(figp, dpi=130); print(f"figure -> {figp}")
    except Exception as e:
        print(f"skipping figure: {e}")

    print(f"\n== budget-alloc {tag} | n={n} crash={n_crash} | tau={a.tau} Rmax={Rmax} ==")
    print(f"  no-repair pass@1={base_pass:.3f}; repair-all ceiling pass@1={ceiling:.3f} "
          f"(total executions {curves['all'][-1][0]})")
    print(f"  {'policy':8} {'final_pass@1':>12} {'total_exec':>11} "
          f"{'exec->90%ceil':>13} {'exec->95%ceil':>13}")
    for k in ["probe", "verbal", "random", "all"]:
        print(f"  {k:8} {result['final_pass@1'][k]:12.3f} {result['total_exec'][k]:11d} "
              f"{result['exec_to_90pct_ceiling'][k]:13d} {result['exec_to_95pct_ceiling'][k]:13d}")
    print(f"  crashes solved: probe investment set {crash_solved_probe}/{n_crash}, repair-all {crash_solved_all}/{n_crash}")
    print("  equal-budget pass@1 (fair comparison at the same execution budget):")
    print("    " + "budget".rjust(8) + "".join(f"{k:>8}" for k in ["probe", "verbal", "random", "all"]))
    for j, B in enumerate(eq_grid):
        print("    " + f"{B:>8}" + "".join(f"{eqb[k][j]:8.3f}" for k in ["probe", "verbal", "random", "all"]))
    print(f"\nresults -> {out}")
    print("Reading: at an equal execution budget, probe pass@1 should exceed verbal/random, "
          "and probe should approach the repair-all ceiling with fewer executions (exec->90%/95%), meaning it spends execution where it matters.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="lcb", choices=["lcb", "codeforces"])
    p.add_argument("--rounds", type=int, default=1, help="repair rounds; >=2 triggers the multi-round ablation (T2+F1 only)")
    p.add_argument("--tau", type=float, default=0.5, help="probe trigger threshold, repair only when P(fail)>tau")
    p.add_argument("--max-problems", type=int, default=0, help="if >0, use only the first N eval problems (smoke test, saves time)")
    p.add_argument("--features-dir", default=HIDDEN_DIR)
    p.add_argument("--pool", default="last")
    p.add_argument("--n-data", type=int, default=450, help="number of dataset problems to load, which supplies test cases to the sandbox")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--sandbox-workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lcb-path", default=None)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--probe-stop", action="store_true",
                   help="halt multi-round on the probe alone (stop when p_fail<=tau, never consulting the sandbox), a pure zero-execution agent loop")
    p.add_argument("--budget-alloc", action="store_true",
                   help="execution-in-the-loop repair (F2 real errors) with the probe as execution-budget allocator, pass@1 vs executions")
    p.add_argument("--alloc-rounds", type=int, default=3,
                   help="budget-alloc, max repair rounds per candidate, halting on verified execution")
    a = p.parse_args()

    mt = a.model.replace("/", "_")
    tag = f"{mt}__{mt}__{a.data}"
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- data (test cases) ----
    items = DS.load_dataset_unified(a.data, a.n_data, a.lcb_path)
    id2item = {it["id"]: it for it in items}

    # ---- features, meta, records, best layer ----
    X, meta, info = tp.load_features(a.features_dir, tag, a.pool)
    recs = {r["sample_id"]: r for r in
            load_jsonl(os.path.join(REC_DIR, f"{mt}__{a.data}.records.jsonl"))}
    pj = json.load(open(os.path.join(PROBE_DIR, f"{tag}.{a.pool}.probe.json")))
    best_li = pj["tasks"]["t1"]["best_layer_idx"]
    layer_hs = info["layers"][best_li]
    print(f"{tag}: t1 best layer idx {best_li} -> hidden_states[{layer_hs}]")

    # ---- split fit/eval groups (no leakage); the probe is fitted on fit only ----
    groups = sorted({m["group"] for m in meta})
    rng.shuffle(groups)
    fit_g = set(groups[:len(groups) // 2])
    fit_rows = [i for i, m in enumerate(meta)
                if not m.get("truncated") and m["group"] in fit_g]
    eval_rows = [i for i, m in enumerate(meta)
                 if not m.get("truncated") and m["group"] not in fit_g
                 and meta[i]["sample_id"] in recs
                 and recs[meta[i]["sample_id"]]["problem_id"] in id2item]

    eval_pids = list(dict.fromkeys(recs[meta[i]["sample_id"]]["problem_id"] for i in eval_rows))
    if a.max_problems > 0:
        allow = set(eval_pids[:a.max_problems])
        eval_rows = [i for i in eval_rows
                     if recs[meta[i]["sample_id"]]["problem_id"] in allow]

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    clf = Pipeline([("sc", StandardScaler()),
                    ("lr", LogisticRegression(class_weight="balanced",
                                              max_iter=2000, C=1.0))])
    clf.fit(X[fit_rows, best_li, :], [meta[i]["true_label"] for i in fit_rows])
    classes = list(clf.classes_)
    pass_idx = classes.index("passed")
    print(f"probe fitted on {len(fit_rows)} fit samples; class order {classes}")

    # ---- assemble eval candidates c0 and probe scores, from stored features, no GPU ----
    cands = []
    for i in eval_rows:
        r = recs[meta[i]["sample_id"]]
        proba = clf.predict_proba(X[i, best_li, :][None])[0]
        fail_probs = {c: proba[classes.index(c)] for c in FAIL if c in classes}
        cands.append({
            "sid": r["sample_id"], "pid": r["problem_id"],
            "problem": r["problem"], "code": r["code"],
            "true": r["true_label"], "verbal": r.get("predicted_label"),
            "conf": r.get("confidence"),
            "p_fail": float(1 - proba[pass_idx]),
            "p_re": float(proba[classes.index("runtime_error")]) if "runtime_error" in classes else 0.0,
            "probe_cls": max(fail_probs, key=fail_probs.get),
        })
    n = len(cands)
    n_crash = sum(c["true"] == "runtime_error" for c in cands)
    print(f"eval: {n} candidates (from {len(set(c['pid'] for c in cands))} problems, true crashes {n_crash})")
    if n == 0:
        raise SystemExit("zero eval candidates, check that the data and features are complete")

    # ---- load model ----
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True).eval()

    cmap = {c["sid"]: c for c in cands}

    # ---- execution-in-the-loop plus probe budget allocation, the mode where pass@1 actually improves ----
    if a.budget_alloc:
        run_budget_alloc(model, tok, clf, classes, pass_idx, cands, id2item, tag, a)
        return

    # ---- self-check: does online hidden-state scoring reproduce the stored-feature p_fail, which decides whether multi-round pf is trustworthy ----
    chk = cands[:min(40, len(cands))]
    _dt = [PR.build_diag_prompt(tok, c["problem"], c["code"]) for c in chk]
    _hv = probe_hidden(model, tok, _dt, layer_hs, a.batch_size, a.max_model_len)
    _pp = clf.predict_proba(_hv)
    _on = np.array([1 - p[pass_idx] for p in _pp])
    _st = np.array([c["p_fail"] for c in chk])
    print(f"  [self-check] online vs stored p_fail: MAD={np.mean(np.abs(_on - _st)):.3f}, "
          f"flips across tau({a.tau}) {int(np.sum((_on > a.tau) != (_st > a.tau)))}/{len(chk)}, "
          f"online mean={_on.mean():.3f} stored mean={_st.mean():.3f}  "
          f"(small MAD and few flips means aligned, so multi-round pf is trustworthy)")

    # ---- R1: generate the repairs every arm needs (union, deduplicated cache) ----
    need = set()
    for c in cands:
        need.add((c["sid"], "generic"))                                  # F0 (any arm)
        if c["true"] != "passed":
            need.add((c["sid"], c["true"]))                              # T3 F1
        if c["verbal"] and c["verbal"] != "passed" and c["verbal"] in HINTS:
            need.add((c["sid"], c["verbal"]))                            # T1 F1
        need.add((c["sid"], c["probe_cls"]))                             # T2 F1
    need = sorted(need)
    print(f"R1 needs {len(need)} repair generations (after dedup)")
    texts = [PR.build_chat(tok, REPAIR_TMPL.format(
                hint=HINTS[hk], problem=cmap[sid]["problem"], code=cmap[sid]["code"]))
             for sid, hk in need]
    gens = gen_batch(model, tok, texts, a.max_new_tokens, a.batch_size, a.max_model_len)
    rcode = {k: extract_code(g) for k, g in zip(need, gens)}
    rlab = {}
    keys = list(rcode)
    labs = sandbox_par([rcode[k] for k in keys],
                       [id2item[cmap[k[0]]["pid"]] for k in keys], a.sandbox_workers)
    for k, l in zip(keys, labs):
        rlab[k] = l

    # ---- diagnostic: label distribution before and after repair, plus a sample dump, which tells whether an all-zero result is a bug or an over-strict metric ----
    from collections import Counter
    raw = {k: g for k, g in zip(need, gens)}
    print("  eval c0 true label distribution :", dict(Counter(c["true"] for c in cands)))
    print("  post-repair label distribution  :", dict(Counter(rlab.values())))
    print("  post-repair turned passed       :", sum(v == "passed" for v in rlab.values()), "/", len(rlab))
    dbg = [{"sid": sid, "hint": hk, "c0_true": cmap[sid]["true"],
            "repaired_label": rlab[(sid, hk)],
            "raw_head": raw[(sid, hk)][:500],
            "code_head": rcode[(sid, hk)][:500]} for (sid, hk) in keys[:10]]
    json.dump(dbg, open(os.path.join(a.out_dir, f"{tag}.repair_debug.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  repair sample dump -> {os.path.join(a.out_dir, tag + '.repair_debug.json')}")

    # ---- outcome of one candidate under one arm ----
    def outcome(c, trigger, feedback, tau):
        """Return (final_label, repair_gens, decide_execs)."""
        if trigger == "T0":
            return c["true"], 0, 0
        if trigger == "T1":
            trig = c["verbal"] is not None and c["verbal"] != "passed"
            cls = c["verbal"] if c["verbal"] in HINTS else "generic"
            ex = 0
        elif trigger == "T2":
            trig = c["p_fail"] > tau
            cls = c["probe_cls"]
            ex = 0
        elif trigger == "T3":
            trig = c["true"] != "passed"
            cls = c["true"] if c["true"] in HINTS else "generic"
            ex = 1                       # c0 must be executed before the true label is known
        else:
            raise ValueError(trigger)
        if not trig:
            return c["true"], 0, ex
        hk = "generic" if feedback == "F0" else (cls if cls in HINTS else "generic")
        return rlab.get((c["sid"], hk), c["true"]), 1, ex

    def agg(trigger, feedback, tau):
        pa = cf = ce = g = ex = 0
        for c in cands:
            fl, gg, ee = outcome(c, trigger, feedback, tau)
            pa += (fl == "passed"); g += gg; ex += ee
            if c["true"] == "runtime_error":
                cf += (fl == "passed")            # crash -> whole problem passes (strict)
                ce += (fl != "runtime_error")     # crash -> at least no longer crashes (loose, more sensitive)
        return {"pass@1": pa / n, "crash_repair_rate": cf / max(n_crash, 1),
                "crash_eliminated_rate": ce / max(n_crash, 1),
                "gens_per_cand": g / n, "execs_per_cand": ex / n, "n_repairs": g}

    arms = [("T0", "F0"), ("T1", "F0"), ("T1", "F1"),
            ("T2", "F0"), ("T2", "F1"), ("T3", "F0"), ("T3", "F1")]
    summary = {f"{t}+{f}": agg(t, f, a.tau) for t, f in arms}

    # ---- tau sweep, free, gives the generation-budget curve ----
    grid = [round(x, 3) for x in np.linspace(0, 1, 21)]
    sweep = {"tau": grid, "T2F0_pass": [], "T2F0_gens": [], "T2F0_crash": [],
             "T2F1_pass": [], "T2F1_gens": [], "T2F1_crash": []}
    for tau in grid:
        for fb, pre in [("F0", "T2F0"), ("F1", "T2F1")]:
            r = agg("T2", fb, tau)
            sweep[pre + "_pass"].append(r["pass@1"])
            sweep[pre + "_gens"].append(r["gens_per_cand"])
            sweep[pre + "_crash"].append(r["crash_repair_rate"])

    # ---- multi-round ablation (T2+F1 only, tau fixed), c0->c1->...->cR with online probe rescoring ----
    multiround = None
    if a.rounds >= 2:
        cur = [dict(c, code_cur=c["code"], lab_cur=c["true"],
                    pf=c["p_fail"], cls=c["probe_cls"]) for c in cands]
        def _elim():
            return sum(x["true"] == "runtime_error" and x["lab_cur"] != "runtime_error"
                       for x in cur) / max(n_crash, 1)
        pass_by = [sum(x["lab_cur"] == "passed" for x in cur) / n]
        crash_by = [sum(x["true"] == "runtime_error" and x["lab_cur"] == "passed"
                        for x in cur) / max(n_crash, 1)]
        elim_by = [_elim()]
        for rd in range(1, a.rounds + 1):
            if a.probe_stop:
                # pure probe control: keep rewriting while the probe says fail (p_fail>tau), never consulting the sandbox
                todo = [x for x in cur if x["pf"] > a.tau]
            else:
                # default: repair only when the probe says fail and the sandbox has not passed yet, which peeks at execution truth
                todo = [x for x in cur if x["lab_cur"] != "passed" and x["pf"] > a.tau]
            if todo:
                rt = [PR.build_chat(tok, REPAIR_TMPL.format(
                        hint=HINTS[x["cls"]], problem=x["problem"], code=x["code_cur"]))
                      for x in todo]
                print(f"  multi-round R{rd}: repairing {len(todo)}")
                go = gen_batch(model, tok, rt, a.max_new_tokens, a.batch_size, a.max_model_len)
                nc = [extract_code(g) for g in go]
                nl = sandbox_par(nc, [id2item[x["pid"]] for x in todo], a.sandbox_workers)
                dt = [PR.build_diag_prompt(tok, x["problem"], code) for x, code in zip(todo, nc)]
                hv = probe_hidden(model, tok, dt, layer_hs, a.batch_size, a.max_model_len)
                pp = clf.predict_proba(hv)
                for x, code, lab, prob in zip(todo, nc, nl, pp):
                    fp = {c: prob[classes.index(c)] for c in FAIL if c in classes}
                    x["code_cur"] = code; x["lab_cur"] = lab
                    x["pf"] = float(1 - prob[pass_idx]); x["cls"] = max(fp, key=fp.get)
            pass_by.append(sum(x["lab_cur"] == "passed" for x in cur) / n)
            crash_by.append(sum(x["true"] == "runtime_error" and x["lab_cur"] == "passed"
                                for x in cur) / max(n_crash, 1))
            elim_by.append(_elim())
        multiround = {"tau": a.tau, "pass_by_round": pass_by,
                      "crash_repair_by_round": crash_by, "crash_eliminated_by_round": elim_by}

    # ---- write results ----
    result = {"tag": tag, "n_cands": n, "n_crash": n_crash, "tau": a.tau,
              "rounds": a.rounds, "classes": classes,
              "summary": summary, "tau_sweep": sweep, "multiround": multiround}
    out = os.path.join(a.out_dir, f"{tag}.repair.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---- two figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(a.out_dir, "figs"), exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(sweep["T2F1_gens"], sweep["T2F1_pass"], "-o", ms=3, label="T2 probe + F1 (sweep $\\tau$)")
        ax[0].plot(sweep["T2F0_gens"], sweep["T2F0_pass"], "-s", ms=3, label="T2 probe + F0")
        for arm, mk in [("T0+F0", "kP"), ("T1+F1", "r^"), ("T3+F1", "g*")]:
            s = summary[arm]; ax[0].plot(s["gens_per_cand"], s["pass@1"], mk, ms=11, label=arm)
        ax[0].set_xlabel("repair generations / candidate"); ax[0].set_ylabel("pass@1")
        ax[0].set_title("Generation budget"); ax[0].legend(fontsize=8)
        for arm, mk in [("T0+F0", "kP"), ("T1+F1", "r^"), ("T2+F1", "bo"), ("T3+F1", "g*")]:
            s = summary[arm]; ax[1].plot(s["execs_per_cand"], s["pass@1"], mk, ms=11, label=arm)
        ax[1].set_xlabel("decision sandbox execs / candidate"); ax[1].set_ylabel("pass@1")
        ax[1].set_title("Execution budget"); ax[1].legend(fontsize=8)
        fig.suptitle(tag); fig.tight_layout()
        figp = os.path.join(a.out_dir, "figs", f"{tag}.repair.png")
        fig.savefig(figp, dpi=130); print(f"figure -> {figp}")
    except Exception as e:
        print(f"skipping figure: {e}")

    # ---- terminal summary ----
    print(f"\n== {tag} | n={n} true_crashes={n_crash} | tau={a.tau} ==")
    print(f"{'arm':9} {'pass@1':>7} {'crashFix':>9} {'crashElim':>10} {'gens/c':>7} {'exec/c':>7}")
    for k in ["T0+F0", "T1+F0", "T1+F1", "T2+F0", "T2+F1", "T3+F0", "T3+F1"]:
        s = summary[k]
        print(f"{k:9} {s['pass@1']:7.3f} {s['crash_repair_rate']:9.3f} "
              f"{s['crash_eliminated_rate']:10.3f} "
              f"{s['gens_per_cand']:7.2f} {s['execs_per_cand']:7.2f}")
    if multiround:
        print("multi-round (T2+F1) pass@1 by round:", [f"{x:.3f}" for x in multiround["pass_by_round"]])
        print("multi-round (T2+F1) crashFix by round:", [f"{x:.3f}" for x in multiround["crash_repair_by_round"]])
        print("multi-round (T2+F1) crashElim by round:", [f"{x:.3f}" for x in multiround["crash_eliminated_by_round"]])
    print(f"\nresults -> {out}")
    print("Reading: compare T2+F1 with T1+F1 (executions equal at 0, so probe triggering should give higher pass@1 and crashFix);")
    print("      then T2+F1 with T3+F1 (the zero-execution probe approaching the oracle execution trigger); T1 crashFix should sit near 0.")


if __name__ == "__main__":
    main()
