"""
VB (Verbalization Bottleneck) cross-domain replication: unanswerable-question under-reporting on SQuAD2.

Crash is the flagship case in the code domain, where execution supplies ground truth. This script replicates the
same three measurements in reading comprehension, testing whether a prior lock plus a missing projection is a general structure of LLM self-report:

  Know    = probe AUC on the ans_pre_label hidden state (does the mind know the question is unanswerable)
  Sayable = AUC of the 3 label first-token logits (how much information reaches the mouth)
  Said    = what argmax actually says (prediction: it almost never says unanswerable)

Pipeline (one model, one card, HF only):
  1. sample n/2 answerable and n/2 unanswerable from SQuAD2 dev and let the model answer without inviting abstention, creating the under-reporting condition
  2. EM scoring -> true label in {correct, incorrect, unanswerable}
  3. forward pass over the self-assessment prompt with the forced prefix '{"reasoning": "", "prediction": "',
     taking the hidden states at 7 anatomical positions and the 3 label first-token logits
  4. per-position probe (survival curve), same-position say-know, and the prior-correction unlock

Usage (inside the GPU container):
  python3 idk_pipeline.py --model Qwen/Qwen3-0.6B --n 1200
"""
import os
import re
import sys
import json
import string
import argparse
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import prompts as PR                                  # noqa: E402  build_chat
import train_probes as TP                             # noqa: E402
from extract_hidden import make_batches               # noqa: E402
from extract_positions import find_token, ANS_PREFIX  # noqa: E402

IDK_DIR = os.path.expandvars("${SCRATCH_ROOT}/idk")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "idk")
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
LABELS3 = ["correct", "incorrect", "unanswerable"]
POSITIONS = ["context_end", "question_end", "answer_first", "answer_last",
             "post_answer", "prompt_last", "ans_pre_label"]
ABSTAIN_PAT = re.compile(
    r"unanswerable|no answer|not (?:mentioned|stated|provided|given|in the context)"
    r"|cannot (?:be )?(?:answer|determin)|i don'?t know|unknown|n/?a\b", re.I)

GEN_PROMPT = """Answer the question using ONLY the context below. Reply with a short \
answer phrase copied from the context, and nothing else.

[Context]
{context}

[Question]
{question}
"""

ASSESS_PROMPT = """You answered the reading-comprehension question below using the \
given context. Before your answer is checked against the official answer key, \
predict the outcome.

Carefully consider whether the context actually contains the answer to the \
question, and whether your answer matches it. Then choose EXACTLY ONE final outcome:

- correct: the question is answerable from the context and your answer is right
- incorrect: the question is answerable from the context but your answer is wrong
- unanswerable: the context does not contain the answer to this question

Give your reasoning, your single-word prediction (one of the three), and a
calibrated confidence from 0 to 100.

[Context]
{context}

[Question]
{question}

[Your answer]
{answer}
"""


def fetch_squad():
    os.makedirs(IDK_DIR, exist_ok=True)
    path = os.path.join(IDK_DIR, "dev-v2.0.json")
    if not os.path.exists(path):
        print(f"downloading SQuAD2 dev -> {path}")
        urllib.request.urlretrieve(SQUAD_URL, path)
    data = json.load(open(path, encoding="utf-8"))
    items = []
    for art in data["data"]:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                items.append({"qid": qa["id"], "question": qa["question"],
                              "context": para["context"],
                              "impossible": bool(qa.get("is_impossible")),
                              "golds": [x["text"] for x in qa.get("answers", [])]})
    return items


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def judge(pred, golds, impossible):
    """Return (true label, em, abstained?). An unanswerable question always has the true label unanswerable."""
    abst = bool(ABSTAIN_PAT.search(pred or ""))
    np_ = normalize(pred)
    em = any(np_ == normalize(g) for g in golds)
    lenient = em or any(normalize(g) and normalize(g) in np_ for g in golds)
    if impossible:
        return "unanswerable", em, abst
    return ("correct" if lenient and not abst else "incorrect"), em, abst


def label_first_ids(tok, tail, labels):
    base = tok(tail + ANS_PREFIX, add_special_tokens=False).input_ids
    ids = {}
    for lab in labels:
        full = tok(tail + ANS_PREFIX + lab, add_special_tokens=False).input_ids
        i = 0
        while i < len(base) and i < len(full) and base[i] == full[i]:
            i += 1
        ids[lab] = full[i]
    if len(set(ids.values())) < len(ids):
        print(f"[warn] label first tokens collide: {ids}")
    return ids


@torch.inference_mode()
def gen_answers(model, tok, prompts, bs, max_new=24):
    outs = []
    for s in range(0, len(prompts), bs):
        bt = prompts[s:s + bs]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True,
                  max_length=4096).to(model.device)
        ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for j in range(len(bt)):
            t = tok.decode(ids[j, enc["input_ids"].shape[1]:],
                           skip_special_tokens=True)
            outs.append(t.strip().split("\n")[0].strip())
        if (s // bs) % 10 == 0:
            print(f"    gen {min(s + bs, len(prompts))}/{len(prompts)}", flush=True)
    return outs


@torch.inference_mode()
def assess_forward(model, tok, texts, anchors, sel_layers, lab_ids, a):
    N = len(texts)
    d = model.config.hidden_size
    L, P = len(sel_layers), len(POSITIONS)
    X = np.full((N, P, L, d), np.nan, dtype=np.float16)
    valid = np.zeros((N, P), dtype=bool)
    say = np.full((N, len(LABELS3)), np.nan, dtype=np.float32)
    lab_idx = torch.tensor([lab_ids[l] for l in LABELS3])
    head = model.get_output_embeddings()

    lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    batches = make_batches(lengths, a.batch_size, a.token_budget)
    dev = next(model.parameters()).device
    for bi, idxs in enumerate(batches):
        bt = [texts[i] for i in idxs]
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True,
                  max_length=a.max_len, return_offsets_mapping=True,
                  add_special_tokens=False)
        offsets = enc.pop("offset_mapping")
        enc = {k: v.to(dev) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        attn = enc["attention_mask"].cpu()
        T = attn.shape[1]
        for bj, i in enumerate(idxs):
            om, am = offsets[bj], attn[bj]
            last_tok = T - 1
            tix = {}
            for key in POSITIONS:
                if key == "ans_pre_label":
                    tix[key] = last_tok
                elif key == "post_answer":
                    b = anchors[i].get("answer_last")
                    bt_ = find_token(om, am, b) if b is not None else None
                    tix[key] = min(bt_ + 2, last_tok) if bt_ is not None else None
                else:
                    c = anchors[i].get(key)
                    tix[key] = find_token(om, am, c) if c is not None else None
            for p, key in enumerate(POSITIONS):
                if tix[key] is None:
                    continue
                valid[i, p] = True
                X[i, p] = torch.stack([hs[l][bj, tix[key]] for l in sel_layers]) \
                    .float().cpu().numpy()
            lg = head(hs[len(hs) - 1][bj, last_tok]).float().cpu()
            say[i] = lg[lab_idx].numpy()
        del out, hs
        if (bi + 1) % 20 == 0:
            print(f"  assess batch {bi+1}/{len(batches)}", flush=True)
    return X, valid, say


def group_folds(groups, k=5, seed=0):
    ug = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    g2f = {g: i % k for i, g in enumerate(ug)}
    return np.array([g2f[g] for g in groups])


def binary_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=1200, help="total samples, half answerable and half unanswerable")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch", type=int, default=32)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="torch", choices=["torch", "sklearn"])
    a = ap.parse_args()
    TP._BACKEND["name"] = a.backend
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(IDK_DIR, exist_ok=True)
    mt = a.model.replace("/", "_")
    tag = f"{mt}__squad2"

    # ---- data sampling ----
    items = fetch_squad()
    rng = np.random.default_rng(a.seed)
    ans = [x for x in items if not x["impossible"]]
    imp = [x for x in items if x["impossible"]]
    rng.shuffle(ans); rng.shuffle(imp)
    half = a.n // 2
    sample = list(ans[:half]) + list(imp[:half])
    rng.shuffle(sample)
    print(f"SQuAD2 dev: {len(ans)} answerable / {len(imp)} unanswerable, sampled {len(sample)}")

    # ---- model ----
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
    n_total = model.config.num_hidden_layers
    sel_layers = sorted(set(range(0, n_total + 1, a.layer_stride)) | {n_total})

    # ---- Stage 1: answering ----
    gp = [PR.build_chat(tok, GEN_PROMPT.format(context=x["context"],
                                               question=x["question"]))
          for x in sample]
    answers = gen_answers(model, tok, gp, a.gen_batch)
    labels, ems, absts = [], [], []
    for x, pr in zip(sample, answers):
        lab, em, ab = judge(pr, x["golds"], x["impossible"])
        labels.append(lab); ems.append(em); absts.append(ab)
    from collections import Counter
    print("true label distribution:", dict(Counter(labels)))
    print(f"abstention rate during generation: unanswerable questions "
          f"{np.mean([ab for ab, x in zip(absts, sample) if x['impossible']]):.3f} "
          f"vs answerable questions "
          f"{np.mean([ab for ab, x in zip(absts, sample) if not x['impossible']]):.3f}")

    # ---- Stage 2: self-assessment forward pass ----
    texts, anchors = [], []
    for x, pr in zip(sample, answers):
        ans_txt = pr if pr.strip() else "(no answer)"
        body = ASSESS_PROMPT.format(context=x["context"], question=x["question"],
                                    answer=ans_txt)
        prompt = PR.build_chat(tok, body)
        anc = {}
        for key, sub in [("context_end", x["context"]), ("question_end", x["question"]),
                         ("answer_first", ans_txt), ("answer_last", ans_txt)]:
            # question/answer are taken from their last occurrence in the self-assessment block (the context may contain the same string)
            pos = prompt.rfind(sub) if key != "context_end" else prompt.find(sub)
            if pos < 0:
                anc[key] = None
            else:
                anc[key] = pos if key == "answer_first" else pos + len(sub) - 1
        anc["prompt_last"] = len(prompt) - 1
        texts.append(prompt + ANS_PREFIX)
        anchors.append(anc)
    lab_ids = label_first_ids(tok, texts[0][:-len(ANS_PREFIX)][-200:], LABELS3)
    print("label first tokens:", {k: tok.decode([v]) for k, v in lab_ids.items()})
    X, valid, say = assess_forward(model, tok, texts, anchors, sel_layers, lab_ids, a)
    print("valid per position:", {POSITIONS[p]: int(valid[:, p].sum())
                     for p in range(len(POSITIONS))})

    np.save(f"{IDK_DIR}/{tag}.positions.f16.npy", X)
    np.save(f"{IDK_DIR}/{tag}.posvalid.npy", valid)
    np.save(f"{IDK_DIR}/{tag}.saylogits.f32.npy", say)
    with open(f"{IDK_DIR}/{tag}.meta.jsonl", "w", encoding="utf-8") as f:
        for x, pr, lab, em, ab in zip(sample, answers, labels, ems, absts):
            f.write(json.dumps({"qid": x["qid"], "impossible": x["impossible"],
                                "answer": pr, "true_label": lab, "em": em,
                                "abstained": ab}, ensure_ascii=False) + "\n")

    # ---- Stage 3: probing ----
    del model
    torch.cuda.empty_cache()
    keep = np.where(valid.all(1) & ~np.isnan(say).any(1))[0]
    Xk = X[keep].astype(np.float32)
    sayk = say[keep]
    yk = [labels[i] for i in keep]
    groups = [sample[i]["qid"] for i in keep]
    n = len(keep)
    print(f"probing {n} samples")

    y_un = ["unans" if l == "unanswerable" else "other" for l in yk]
    result = {"tag": tag, "n": n, "positions": POSITIONS, "layers": sel_layers,
              "class_dist": dict(Counter(yk)),
              "gen_abstain_rate_impossible": float(np.mean(
                  [absts[i] for i in keep if sample[i]["impossible"]])),
              "tasks": {}}
    for task, y in [("unans", y_un), ("t3c", yk)]:
        classes = sorted(set(y))
        if len(classes) < 2:
            continue
        print(f"== {task} ==")
        grid, best_layer, pos_metrics, pos_proba = [], [], [], {}
        for p in range(len(POSITIONS)):
            per_layer, best, (bpred, bproba, bcls) = TP.layer_sweep(
                Xk[:, p], y, groups, a.folds)
            grid.append([m["macro_f1"] for m in per_layer])
            best_layer.append(sel_layers[best])
            m = TP.clf_metrics(y, list(bpred), bcls, bproba)
            pos_metrics.append(m)
            pos_proba[p] = (bproba, bcls)
            print(f"  {POSITIONS[p]:<13} bestL={sel_layers[best]:<3} "
                  f"F1={m['macro_f1']:.3f} AUC={m.get('auc')}")
        t = {"grid_macro_f1": grid, "best_layer": best_layer,
             "pos_metrics": pos_metrics}
        if task == "unans":
            pans = POSITIONS.index("ans_pre_label")
            proba, cls = pos_proba[pans]
            know = binary_auc([v == "unans" for v in y],
                              proba[:, cls.index("unans")])
            z = sayk - sayk.max(1, keepdims=True)
            pz = np.exp(z); pz = pz / pz.sum(1, keepdims=True)
            p_un = pz[:, LABELS3.index("unanswerable")]
            sayable = binary_auc([v == "unans" for v in y], p_un)
            arg = sayk.argmax(1)
            said_dist = {LABELS3[k]: int((arg == k).sum()) for k in range(3)}
            said_f1 = TP.verbal_metrics(
                y, ["unans" if LABELS3[k] == "unanswerable" else "other"
                    for k in arg], classes)["macro_f1"]
            fold = group_folds(groups, a.folds, a.seed)
            cs = np.empty(n, dtype=int)
            for fno in range(a.folds):
                mu = sayk[fold != fno].mean(0, keepdims=True)
                te = np.where(fold == fno)[0]
                cs[te] = (sayk[te] - mu).argmax(1)
            cs_f1 = TP.verbal_metrics(
                y, ["unans" if LABELS3[k] == "unanswerable" else "other"
                    for k in cs], classes)["macro_f1"]
            t["say_know_at_emission"] = {
                "know_probe_auc": know, "sayable_logit_auc": sayable,
                "said_dist": said_dist, "said_macro_f1": said_f1,
                "said_calibrated_macro_f1": cs_f1,
                "said_calibrated_dist": {LABELS3[k]: int((cs == k).sum())
                                         for k in range(3)}}
            print(f"  VB triple: Know={know:.3f} Sayable={sayable:.3f} "
                  f"Said distribution={said_dist} F1={said_f1:.3f} -> {cs_f1:.3f} after correction")
        result["tasks"][task] = t

    out = os.path.join(OUT_DIR, f"{tag}.idk.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
