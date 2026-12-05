"""
Semantic-pair control, stage A (CPU): edit-distance-matched RE / non-RE mutation pairs.

Table 3(a) pairs each base program with a minimal mutation whose suite outcome becomes runtime_error.
On its own that cannot separate RE-specific sensitivity from sensitivity to generic code corruption.
This script builds the missing control: for every passing base it applies the SAME family of one-site
AST mutations, executes each mutant on the benchmark harness, and keeps one mutant whose outcome is
runtime_error (RE arm) and one whose outcome is wrong_answer (WA arm), matched on character edit distance
to the base (and, when possible, on mutation operator).

Mutation operators (one site, spliced into the original source so every other byte is unchanged):
  const   integer literal k -> k+1 / k-1
  binop   arithmetic operator swap (+ <-> -, * -> +, // -> *, % -> //), also inside augmented assignment
  cmp     comparison swap (< <-> <=, > <-> >=, == <-> !=)
  boolop  and <-> or
  index   subscript offset x[e] -> x[e+1] / x[e-1]
The operator decides only the edit; the sandbox decides which arm a mutant lands in, so both arms are
drawn from the same edit distribution rather than from hand-written "crash" and "bug" templates.

Output (one row per matched base):
  results/mutations/{stem}.pairs.jsonl   base + re + wa programs, operator, char/token edit distance, labels
  results/mutations/{stem}.mutants.jsonl every executed mutant (for the operator x outcome table)
  results/mutations/{stem}.build.json    counts and matching summary

Usage:
  python mut_build.py --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl --data lcb \
      --tokenizer Qwen/Qwen3-8B --n-bases 200 --workers 16
"""
import os
import re
import sys
import ast
import json
import random
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import data_loaders as DS  # noqa: E402
import sandbox as SB       # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "mutations")

BINOP_SWAP = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "+"),
              ast.FloorDiv: ("//", "*"), ast.Mod: ("%", "//")}
CMP_SWAP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="),
            ast.GtE: (">=", ">"), ast.Eq: ("==", "!="), ast.NotEq: ("!=", "==")}
BOOL_SWAP = {ast.And: ("and", "or"), ast.Or: ("or", "and")}


# ---------------- source positions ----------------
class Src:
    """Maps ast (lineno, utf-8 byte col) positions to absolute character offsets."""

    def __init__(self, code):
        self.code = code
        self.starts, pos = [], 0
        self.lines = code.splitlines(keepends=True)
        for ln in self.lines:
            self.starts.append(pos)
            pos += len(ln)

    def off(self, lineno, col):
        line = self.lines[lineno - 1]
        return self.starts[lineno - 1] + len(line.encode("utf-8")[:col].decode("utf-8", "ignore"))

    def span(self, node):
        return self.off(node.lineno, node.col_offset), self.off(node.end_lineno, node.end_col_offset)


def _gap_edit(src, a_end, b_start, old, new):
    """Replace the operator token `old` that sits alone (modulo whitespace and parentheses) between two operands."""
    gap = src.code[a_end:b_start]
    if re.sub(r"[\s()\\]", "", gap) != old:
        return None
    i = gap.index(old)
    return (a_end + i, a_end + i + len(old), new)


def enumerate_edits(code):
    """All one-site edits as (op, start, end, replacement)."""
    tree = ast.parse(code)
    src = Src(code)
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            s, e = src.span(node)
            if not code[s:e].isdigit():
                continue
            for v in (node.value + 1, node.value - 1):
                if v >= 0:
                    edits.append(("const", s, e, str(v)))
        elif isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAP:
            old, new = BINOP_SWAP[type(node.op)]
            ed = _gap_edit(src, src.span(node.left)[1], src.span(node.right)[0], old, new)
            if ed:
                edits.append(("binop",) + ed)
        elif isinstance(node, ast.AugAssign) and type(node.op) in BINOP_SWAP:
            old, new = BINOP_SWAP[type(node.op)]
            ed = _gap_edit(src, src.span(node.target)[1], src.span(node.value)[0],
                           old + "=", new + "=")
            if ed:
                edits.append(("binop",) + ed)
        elif isinstance(node, ast.Compare):
            lefts = [node.left] + node.comparators[:-1]
            for op, l, r in zip(node.ops, lefts, node.comparators):
                if type(op) in CMP_SWAP:
                    old, new = CMP_SWAP[type(op)]
                    ed = _gap_edit(src, src.span(l)[1], src.span(r)[0], old, new)
                    if ed:
                        edits.append(("cmp",) + ed)
        elif isinstance(node, ast.BoolOp):
            old, new = BOOL_SWAP[type(node.op)]
            for l, r in zip(node.values[:-1], node.values[1:]):
                ed = _gap_edit(src, src.span(l)[1], src.span(r)[0], old, new)
                if ed:
                    edits.append(("boolop",) + ed)
        elif isinstance(node, ast.Subscript) and not isinstance(node.slice, (ast.Slice, ast.Tuple)):
            s, e = src.span(node.slice)
            for d in ("+1", "-1"):
                edits.append(("index", e, e, d))
    return edits


def apply_edit(code, edit):
    _, s, e, rep = edit
    return code[:s] + rep + code[e:]


# ---------------- edit distance ----------------
def levenshtein(a, b):
    """Exact Levenshtein on strings or token lists; the common prefix/suffix is stripped first (a single-site edit keeps the DP tiny)."""
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    a, b = a[i:], b[i:]
    j = 0
    while j < len(a) and j < len(b) and a[-1 - j] == b[-1 - j]:
        j += 1
    a, b = a[:len(a) - j], b[:len(b) - j]
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for x in range(1, len(a) + 1):
        cur = [x] + [0] * len(b)
        for y in range(1, len(b) + 1):
            cur[y] = min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (a[x - 1] != b[y - 1]))
        prev = cur
    return prev[-1]


# ---------------- execution ----------------
def _run(args):
    code, item = args
    return SB.run_code(code, item)


def run_parallel(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run, jobs, chunksize=4))


# ---------------- selection and matching ----------------
def pick_bases(recs, n, seed):
    """Passing, non-truncated programs; round-robin over problems so the bases spread across tasks."""
    rng = random.Random(seed)
    by_prob = defaultdict(list)
    for r in recs:
        if r.get("truncated") or r["true_label"] != "passed" or not r["code"].strip():
            continue
        try:
            ast.parse(r["code"])
        except SyntaxError:
            continue
        by_prob[r["problem_id"]].append(r)
    for v in by_prob.values():
        rng.shuffle(v)
    probs = sorted(by_prob)
    rng.shuffle(probs)
    out, rnd = [], 0
    while len(out) < n and any(len(by_prob[p]) > rnd for p in probs):
        for p in probs:
            if len(by_prob[p]) > rnd and len(out) < n:
                out.append(by_prob[p][rnd])
        rnd += 1
    return out


def match(re_list, wa_list, tol, require_same_op):
    """Pick (RE, WA) minimising |ed_RE - ed_WA|, then operator mismatch, then total edit size."""
    best = None
    for r in re_list:
        for w in wa_list:
            same = r["op"] == w["op"]
            if require_same_op and not same:
                continue
            d = abs(r["ed_char"] - w["ed_char"])
            if d > tol:
                continue
            key = (d, not same, r["ed_char"] + w["ed_char"])
            if best is None or key < best[0]:
                best = (key, r, w)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--data", default="lcb", help="dataset spec for the test suites (lcb / codeforces)")
    ap.add_argument("--lcb-path", default=None)
    ap.add_argument("--tokenizer", default=None, help="model id; also reports token-level edit distance")
    ap.add_argument("--n-bases", type=int, default=200)
    ap.add_argument("--max-cands", type=int, default=30, help="max mutants executed per base")
    ap.add_argument("--ed-tol", type=int, default=1, help="max |char edit distance RE - WA| for a match")
    ap.add_argument("--require-same-op", action="store_true", help="also require the same mutation operator")
    ap.add_argument("--time-limit", type=float, default=2.0, help="per-test cap for bases and mutants")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6,
                    help="mutants executed per base per round; a base stops as soon as it has a matched pair")
    ap.add_argument("--shard", default=None, help="i/n: process only bases with rank %% n == i")
    ap.add_argument("--merge", type=int, default=None, help="merge n shard outputs into the final files")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.basename(a.records).replace(".records.jsonl", "")
    if a.merge:
        return merge_shards(stem, a)
    shard_i, shard_n = (int(x) for x in a.shard.split("/")) if a.shard else (0, 1)
    out_stem = f"{stem}.shard{shard_i}of{shard_n}" if a.shard else stem
    rng = random.Random(a.seed)

    recs = [json.loads(l) for l in open(a.records, encoding="utf-8")]
    items = {it["id"]: it for it in DS.load_dataset_unified(a.data, None, a.lcb_path)}
    # oversample bases: some lose their pass under the capped time limit or yield no matchable pair.
    # rank = position in the seeded round-robin order; shards split on it and the merge restores it.
    bases = [dict(b, _rank=k) for k, b in enumerate(pick_bases(recs, 3 * a.n_bases, a.seed))
             if b["problem_id"] in items]
    bases = [b for b in bases if b["_rank"] % shard_n == shard_i]
    target = -(-a.n_bases // shard_n) + 5   # ceil share plus a small margin
    print(f"{len(recs)} records -> {len(bases)} candidate passing bases (shard {shard_i}/{shard_n}, "
          f"target {target} pairs)", flush=True)

    def item_for(pid):
        it = items[pid]
        return dict(it, time_limit=min(float(it.get("time_limit") or 5), a.time_limit))

    # 1) re-verify bases under the same harness and time cap the mutants get
    labels = run_parallel([(b["code"], item_for(b["problem_id"])) for b in bases], a.workers)
    bases = [b for b, lab in zip(bases, labels) if lab == "passed"]
    print(f"{len(bases)} bases still pass under the {a.time_limit}s cap", flush=True)

    # 2) per-base shuffled candidate queues of one-site mutants
    queues = []
    for b in bases:
        seen, cands = set(), []
        for ed in enumerate_edits(b["code"]):
            mc = apply_edit(b["code"], ed)
            if mc in seen or mc == b["code"]:
                continue
            try:
                ast.parse(mc)
            except SyntaxError:
                continue
            seen.add(mc)
            cands.append((ed, mc))
        rng.shuffle(cands)
        queues.append(cands[:a.max_cands])

    # 3) execute in rounds; a base leaves the pool once it has an edit-distance-matched (RE, WA) pair
    per_base = defaultdict(lambda: {"runtime_error": [], "wrong_answer": []})
    op_outcome = Counter()
    matched, n_exec = {}, 0
    fm = open(os.path.join(OUT_DIR, f"{out_stem}.mutants.jsonl"), "w", encoding="utf-8")
    rnd = 0
    while len(matched) < target:
        jobs, owners = [], []
        for bi, q in enumerate(queues):
            if bi in matched:
                continue
            for ed, mc in q[rnd * a.batch:(rnd + 1) * a.batch]:
                jobs.append((mc, item_for(bases[bi]["problem_id"])))
                owners.append((bi, ed))
        if not jobs:
            break
        mlabels = run_parallel(jobs, a.workers)
        n_exec += len(jobs)
        for (bi, ed), (mc, _), lab in zip(owners, jobs, mlabels):
            b = bases[bi]
            m = {"base_id": b["sample_id"], "op": ed[0], "line": b["code"].count("\n", 0, ed[1]) + 1,
                 "label": lab, "ed_char": levenshtein(b["code"], mc), "code": mc}
            op_outcome[(ed[0], lab)] += 1
            fm.write(json.dumps(m, ensure_ascii=False) + "\n")
            if lab in per_base[bi]:
                per_base[bi][lab].append(m)
        for bi in {o[0] for o in owners}:
            got = per_base[bi]
            if got["runtime_error"] and got["wrong_answer"]:
                m = match(got["runtime_error"], got["wrong_answer"], a.ed_tol, a.require_same_op)
                if m is not None:
                    matched[bi] = m
        rnd += 1
        print(f"  round {rnd}: executed {len(jobs)} (total {n_exec}), matched {len(matched)}/{target}",
              flush=True)
    fm.close()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)

    pairs = []
    for bi in sorted(matched, key=lambda i: bases[i]["_rank"]):
        b = bases[bi]
        _, r, w = matched[bi]
        for arm in (r, w):
            if tok is not None:
                arm["ed_tok"] = levenshtein(tok(b["code"], add_special_tokens=False).input_ids,
                                            tok(arm["code"], add_special_tokens=False).input_ids)
        pairs.append({
            "rank": b["_rank"], "base_id": b["sample_id"], "problem_id": b["problem_id"], "group": b["group"],
            "source": b["source"], "problem": b["problem"], "base_code": b["code"],
            "re": r, "wa": w, "same_op": r["op"] == w["op"],
        })
    if not a.shard:
        pairs = pairs[:a.n_bases]
    write_outputs(out_stem, pairs, len(bases), n_exec, op_outcome, a, tok is not None)


def write_outputs(out_stem, pairs, n_bases_verified, n_exec, op_outcome, a, has_tok):
    with open(os.path.join(OUT_DIR, f"{out_stem}.pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    summary = {
        "records": a.records, "n_verified_bases": n_bases_verified, "n_mutants": n_exec,
        "n_pairs": len(pairs), "n_problems": len({p["problem_id"] for p in pairs}),
        "same_op_rate": mean([p["same_op"] for p in pairs]),
        "ed_char_mean": {"re": mean([p["re"]["ed_char"] for p in pairs]),
                         "wa": mean([p["wa"]["ed_char"] for p in pairs])},
        "ed_tok_mean": ({"re": mean([p["re"]["ed_tok"] for p in pairs]),
                         "wa": mean([p["wa"]["ed_tok"] for p in pairs])} if has_tok else None),
        "pair_ops": {"re": dict(Counter(p["re"]["op"] for p in pairs)),
                     "wa": dict(Counter(p["wa"]["op"] for p in pairs))},
        "op_x_outcome": {f"{op}|{lab}": n for (op, lab), n in sorted(op_outcome.items())},
        "args": vars(a),
    }
    json.dump(summary, open(os.path.join(OUT_DIR, f"{out_stem}.build.json"), "w"), indent=2)
    print(json.dumps({k: summary[k] for k in
                      ["n_pairs", "n_problems", "same_op_rate", "ed_char_mean", "ed_tok_mean", "pair_ops"]},
                     indent=2))
    if not a.shard and len(pairs) < a.n_bases:
        print(f"[warn] only {len(pairs)}/{a.n_bases} matched pairs; raise --max-cands or --ed-tol, "
              f"or regenerate with more samples", flush=True)


def merge_shards(stem, a):
    """Concatenate shard outputs, restore the seeded base order, keep the first n_bases pairs."""
    n = a.merge
    pairs, n_verified, n_exec, op_outcome = [], 0, 0, Counter()
    has_tok = False
    with open(os.path.join(OUT_DIR, f"{stem}.mutants.jsonl"), "w", encoding="utf-8") as fm:
        for i in range(n):
            s = f"{stem}.shard{i}of{n}"
            pairs += [json.loads(l) for l in open(os.path.join(OUT_DIR, f"{s}.pairs.jsonl"), encoding="utf-8")]
            b = json.load(open(os.path.join(OUT_DIR, f"{s}.build.json")))
            n_verified += b["n_verified_bases"]
            n_exec += b["n_mutants"]
            has_tok = has_tok or b["ed_tok_mean"] is not None
            for k, v in b["op_x_outcome"].items():
                op_outcome[tuple(k.split("|"))] += v
            fm.write(open(os.path.join(OUT_DIR, f"{s}.mutants.jsonl"), encoding="utf-8").read())
    pairs = sorted(pairs, key=lambda p: p["rank"])[:a.n_bases]
    a.shard = None
    write_outputs(stem, pairs, n_verified, n_exec, op_outcome, a, has_tok)


if __name__ == "__main__":
    main()
