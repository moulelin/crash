"""
Semantic-pair control, stage B (GPU): frozen-probe readout on edit-distance-matched RE / WA mutation pairs.

For each base program from mut_build.py there is an RE mutant and a WA mutant with matched edit distance.
If the probe tracks generic code corruption, both mutants raise its RE score about equally; if it is
RE-specific, the RE mutant raises it more than the WA mutant (and the WA mutant should instead move the WA score).

Freezing and leakage: the 5-way linear probe is trained on the original records only (the same diagnostic-prompt
last-token states as extract_hidden). Training uses GroupKFold over problems/contests; each pair is scored by the
fold model whose training side excludes its problem, so a base never scores itself and no mutant ever selects a
layer, refits a weight, or picks a threshold. The TF-IDF surface baseline of train_probes is run through the same folds.

Reported per readout (probe, surface), all with 95% CIs from a problem-clustered bootstrap:
  RE score  P(d>0) and AUC(base vs mutant) for each arm; the specificity contrasts
            P(s_RE(RE mut) > s_RE(WA mut)), AUC(WA mut vs RE mut), and AUC_RE - AUC_WA
  WA score  the mirror contrasts, (WA arm should move it more if the readout is outcome-specific)
  fail      1 - P(passed): the generic-corruption readout, expected to rise for both arms

Usage:
  python mut_probe.py --model Qwen/Qwen3-8B \
      --records results/records/Qwen_Qwen3-8B__lcb.records.jsonl \
      --pairs results/mutations/Qwen_Qwen3-8B__lcb.pairs.jsonl
  # reuse a fixed layer: --layer 24 ; reuse extract_hidden output automatically if it exists in --feat-dir
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                                        # noqa: E402
import train_probes as TP                                   # noqa: E402
from extract_hidden import forward_extract, META_KEYS       # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "mutations")
DEFAULT_FEAT = os.path.expandvars("${SCRATCH_ROOT}/hidden")
ARMS = ["base", "re", "wa"]


def load_model(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dm = a.device_map or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map=dm).eval()
    return tok, model


def diag_texts(tok, problems, codes):
    texts, spans = [], []
    for prob, code in zip(problems, codes):
        t = PR.build_diag_prompt(tok, prob, code)
        cs = t.find(code) if code else -1
        texts.append(t)
        spans.append((cs, cs + len(code)) if cs >= 0 else None)
    return texts, spans


def record_features(a, recs, tok_model):
    """Last-token states of the original records: reuse extract_hidden output if present, else extract here."""
    stem = os.path.basename(a.records).replace(".records.jsonl", "")
    tag = f"{a.model.replace('/', '_')}__{stem}"
    npy = os.path.join(a.feat_dir, f"{tag}.last.f16.npy")
    if os.path.exists(npy):
        X = np.load(npy)
        meta = TP.load_jsonl(os.path.join(a.feat_dir, f"{tag}.meta.jsonl"))
        layers = json.load(open(os.path.join(a.feat_dir, f"{tag}.info.json")))["layers"]
        print(f"[reuse] {npy} {X.shape}", flush=True)
        row = {m["sample_id"]: i for i, m in enumerate(meta)}
        return X[[row[r["sample_id"]] for r in recs]], layers
    tok, model = tok_model()
    n_total = model.config.num_hidden_layers
    layers = sorted(set(range(0, n_total + 1, a.layer_stride)) | {n_total})
    texts, spans = diag_texts(tok, [r["problem"] for r in recs], [r["code"] for r in recs])
    print(f"extracting {len(texts)} records at {len(layers)} layers", flush=True)
    X, _, _, _ = forward_extract(model, tok, texts, spans, layers, a)
    os.makedirs(a.feat_dir, exist_ok=True)
    np.save(npy, X)
    with open(os.path.join(a.feat_dir, f"{tag}.meta.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps({k: r.get(k) for k in META_KEYS}, ensure_ascii=False) + "\n")
    json.dump({"model": a.model, "records": a.records, "layers": layers,
               "hidden_size": model.config.hidden_size, "max_len": a.max_len},
              open(os.path.join(a.feat_dir, f"{tag}.info.json"), "w"), indent=2)
    return X, layers


# ---------------- fold-wise frozen readouts ----------------
def fold_scores(Xtr_all, y, groups, pair_groups, pair_feats, n_folds, fit_score):
    """Fit on each fold's training records, score the pairs whose group is held out in that fold.
    Returns {arm: [P, C] probabilities} and the class list."""
    from sklearn.model_selection import GroupKFold
    classes = sorted(set(y))
    P = len(pair_groups)
    out = {arm: np.full((P, len(classes)), np.nan) for arm in ARMS}
    for tr, te in GroupKFold(n_splits=n_folds).split(Xtr_all, y, groups):
        held = {groups[i] for i in te}
        pidx = [j for j in range(P) if pair_groups[j] in held]
        if not pidx:
            continue
        probs, cls = fit_score(tr, {arm: [pair_feats[arm][j] for j in pidx] for arm in ARMS})
        for arm in ARMS:
            for c_i, c in enumerate(cls):
                out[arm][pidx, classes.index(c)] = probs[arm][:, c_i]
    for arm in ARMS:
        out[arm] = np.nan_to_num(out[arm], nan=0.0)
    return out, classes


def probe_fit_score(X, y):
    def f(tr, arms):
        clf = TP.make_probe()
        clf.fit(X[tr], [y[i] for i in tr])
        return {arm: clf.predict_proba(np.stack(v)) for arm, v in arms.items()}, list(clf.classes_)
    return f


def surface_fit_score(codes, y):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy import sparse

    def feats(vec, cs):
        num = sparse.csr_matrix(np.asarray([[len(c) / 1000.0, c.count("\n") / 100.0] for c in cs]))
        return sparse.hstack([vec.transform(cs), num]).tocsr()

    def f(tr, arms):
        vec = TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z_]+|[^\sA-Za-z_]",
                              max_features=3000)
        vec.fit([codes[i] for i in tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(feats(vec, [codes[i] for i in tr]), [y[i] for i in tr])
        return {arm: clf.predict_proba(feats(vec, v)) for arm, v in arms.items()}, list(clf.classes_)
    return f


# ---------------- paired statistics ----------------
def auc(neg, pos):
    """P(pos > neg) + 0.5 P(tie), i.e. the Mann-Whitney AUC."""
    from scipy.stats import rankdata
    neg, pos = np.asarray(neg), np.asarray(pos)
    ranks = rankdata(np.concatenate([neg, pos]))
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def contrasts(s, idx):
    b, r, w = s["base"][idx], s["re"][idx], s["wa"][idx]
    auc_re, auc_wa = auc(b, r), auc(b, w)
    return {
        "re_up": float(np.mean(r > b)), "wa_up": float(np.mean(w > b)),
        "re_mean_delta": float(np.mean(r - b)), "wa_mean_delta": float(np.mean(w - b)),
        "auc_base_vs_re": auc_re, "auc_base_vs_wa": auc_wa, "d_auc_re_minus_wa": auc_re - auc_wa,
        "p_re_gt_wa": float(np.mean(r > w)), "auc_wa_vs_re": auc(w, r),
    }


def bootstrap(score_sets, pair_groups, n_boot, seed):
    """score_sets: {name: {arm: [P]}}. Problem-clustered bootstrap over all readouts jointly,
    so probe-minus-surface differences share draws."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(pair_groups))
    members = {g: [j for j, x in enumerate(pair_groups) if x == g] for g in uniq}
    allidx = np.arange(len(pair_groups))
    point = {k: contrasts(v, allidx) for k, v in score_sets.items()}
    draws = {k: {m: [] for m in point[k]} for k in point}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))])
        for k, v in score_sets.items():
            for m, val in contrasts(v, idx).items():
                draws[k][m].append(val)
    out = {}
    for k in point:
        out[k] = {m: {"est": point[k][m],
                      "ci": [float(np.percentile(draws[k][m], 2.5)), float(np.percentile(draws[k][m], 97.5))]}
                  for m in point[k]}
    # paired probe-minus-surface differences on the headline specificity contrasts
    for score in ("p_re", "fail"):
        pk, sk = f"probe:{score}", f"surface:{score}"
        if pk in point and sk in point:
            for m in ("auc_wa_vs_re", "d_auc_re_minus_wa", "auc_base_vs_re"):
                d = np.asarray(draws[pk][m]) - np.asarray(draws[sk][m])
                out.setdefault(f"probe_minus_surface:{score}", {})[m] = {
                    "est": point[pk][m] - point[sk][m],
                    "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def fmt(x):
    return f"{x['est']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--feat-dir", default=DEFAULT_FEAT)
    ap.add_argument("--layer", type=int, default=None,
                    help="fixed layer index (model layer number); default = best OOF 5-way macro-F1 on the records")
    ap.add_argument("--layer-stride", type=int, default=2, help="layers extracted for the records when not cached")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--backend", choices=["auto", "sklearn", "torch"], default="auto")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.backend == "torch" or (a.backend == "auto" and torch.cuda.is_available()):
        TP._BACKEND["name"] = "torch"

    cache = {}

    def tok_model():
        if "m" not in cache:
            cache["m"] = load_model(a)
        return cache["m"]

    recs = [r for r in TP.load_jsonl(a.records) if not r.get("truncated") and r.get("code", "").strip()]
    pairs = TP.load_jsonl(a.pairs)
    y = [r["true_label"] for r in recs]
    groups = [r["group"] for r in recs]
    pair_groups = [p["group"] for p in pairs]
    missing = set(pair_groups) - set(groups)
    assert not missing, f"pair groups absent from the training records: {sorted(missing)[:5]}"
    print(f"{len(recs)} training records, {len(pairs)} pairs over {len(set(pair_groups))} groups", flush=True)

    # ---- records: features and layer ----
    Xr, layers = record_features(a, recs, tok_model)
    if a.layer is None:
        print("selecting layer by OOF 5-way macro-F1 on the records (mutants are not involved)", flush=True)
        _, li, _ = TP.layer_sweep(Xr.astype(np.float32), y, groups, a.folds)
    else:
        li = layers.index(a.layer)
    layer = layers[li]
    X = Xr[:, li, :].astype(np.float32)
    print(f"probe layer = {layer}", flush=True)

    # ---- pairs: features at the same layer, same prompt builder ----
    stem = os.path.basename(a.pairs).replace(".pairs.jsonl", "")
    pnpy = os.path.join(OUT_DIR, f"{a.model.replace('/', '_')}__{stem}.pairs.L{layer}.f16.npy")
    if os.path.exists(pnpy):
        Xp = np.load(pnpy)
        print(f"[reuse] {pnpy}", flush=True)
    else:
        tok, model = tok_model()
        codes = [c for p in pairs for c in (p["base_code"], p["re"]["code"], p["wa"]["code"])]
        probs = [p["problem"] for p in pairs for _ in ARMS]
        texts, spans = diag_texts(tok, probs, codes)
        last, _, _, _ = forward_extract(model, tok, texts, spans, [layer], a)
        Xp = last[:, 0, :].reshape(len(pairs), len(ARMS), -1)
        np.save(pnpy, Xp)
    pair_feats = {arm: Xp[:, k, :].astype(np.float32) for k, arm in enumerate(ARMS)}
    pair_codes = {"base": [p["base_code"] for p in pairs], "re": [p["re"]["code"] for p in pairs],
                  "wa": [p["wa"]["code"] for p in pairs]}

    # ---- frozen readouts, fold-wise ----
    readouts = {
        "probe": fold_scores(X, y, groups, pair_groups, pair_feats, a.folds, probe_fit_score(X, y)),
        "surface": fold_scores(X, y, groups, pair_groups, pair_codes, a.folds,
                               surface_fit_score([r["code"] for r in recs], y)),
    }
    score_sets = {}
    for name, (prob, classes) in readouts.items():
        ci = {c: classes.index(c) for c in classes}
        score_sets[f"{name}:p_re"] = {arm: prob[arm][:, ci["runtime_error"]] for arm in ARMS}
        score_sets[f"{name}:p_wa"] = {arm: prob[arm][:, ci["wrong_answer"]] for arm in ARMS}
        score_sets[f"{name}:fail"] = {arm: 1.0 - prob[arm][:, ci["passed"]] for arm in ARMS}

    stats = bootstrap(score_sets, pair_groups, a.n_boot, a.seed)
    ed = {arm: [p[arm]["ed_char"] for p in pairs] for arm in ("re", "wa")}
    res = {
        "model": a.model, "records": a.records, "pairs": a.pairs, "layer": layer,
        "n_pairs": len(pairs), "n_groups": len(set(pair_groups)),
        "same_op_rate": float(np.mean([p["same_op"] for p in pairs])),
        "ed_char_mean": {k: float(np.mean(v)) for k, v in ed.items()},
        "stats": stats,
    }
    out = os.path.join(OUT_DIR, f"{a.model.replace('/', '_')}__{stem}.q3.json")
    json.dump(res, open(out, "w"), indent=2)
    with open(os.path.join(OUT_DIR, f"{a.model.replace('/', '_')}__{stem}.q3.scores.jsonl"), "w") as f:
        for j, p in enumerate(pairs):
            row = {"base_id": p["base_id"], "group": p["group"], "re_op": p["re"]["op"], "wa_op": p["wa"]["op"]}
            for k, v in score_sets.items():
                row[k] = {arm: float(v[arm][j]) for arm in ARMS}
            f.write(json.dumps(row) + "\n")

    # ---- report ----
    print(f"\n=== Q3 {a.model} | {stem} | layer {layer} | {len(pairs)} pairs, "
          f"{res['n_groups']} groups | edit dist RE {res['ed_char_mean']['re']:.2f} "
          f"vs WA {res['ed_char_mean']['wa']:.2f} | same-op {res['same_op_rate']:.0%} ===")
    rows = [("P(Δ>0) RE mut", "re_up"), ("P(Δ>0) WA mut", "wa_up"),
            ("AUC base vs RE mut", "auc_base_vs_re"), ("AUC base vs WA mut", "auc_base_vs_wa"),
            ("AUC_RE − AUC_WA", "d_auc_re_minus_wa"),
            ("P(s(RE mut) > s(WA mut))", "p_re_gt_wa"), ("AUC WA mut vs RE mut", "auc_wa_vs_re")]
    for score, title in (("p_re", "RE score P(runtime_error)"), ("p_wa", "WA score P(wrong_answer)"),
                         ("fail", "generic fail score 1 − P(passed)")):
        print(f"\n[{title}]")
        print(f"  {'':28} {'probe':>26} {'surface':>26}")
        for lab, m in rows:
            print(f"  {lab:28} {fmt(stats[f'probe:{score}'][m]):>26} {fmt(stats[f'surface:{score}'][m]):>26}")
    for score in ("p_re", "fail"):
        d = stats[f"probe_minus_surface:{score}"]
        print(f"\nprobe − surface ({score}): " + "; ".join(f"{m} {fmt(v)}" for m, v in d.items()))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
