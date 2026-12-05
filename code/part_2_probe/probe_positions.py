"""
E1 (mechanism experiment) Stage 2: position-resolved probing. Reads the artifacts of extract_positions.py and outputs:

  1. survival curve   probe macro-F1 per anatomical position and layer (task re = runtime_error vs rest,
                and t1 = 5 classes). Shows where the crash signal appears and where it dies.
  2. transfer matrix  train at position i's best layer, test at position j and the same layer (same GroupKFold split),
                testing whether one signal moves or each position carries its own.
  3. same-position say-know  at ans_pre_label, where the model's next token is the label itself:
                the probe reads the hidden state (know) against the logits of the 5 label first tokens (say).
                Both come from the same position in the same forward pass, the finest-grained say-know comparison there is.
  4. rr control   once the recorded reasoning fills the prefix, is the signal at the ans position erased by the reasoning text.

Reading (preregistered):
  a signal strong over the code region but gone by prompt_last/ans_pre_label means aggregation failure (it was never written into the readout);
  a signal alive at ans_pre_label while the say logits still do not report a crash means expression failure (decoding does not use it).

Usage:
  python probe_positions.py --tag Qwen_Qwen3-0.6B__Qwen_Qwen3-0.6B__lcb \
      --records results/records/Qwen_Qwen3-0.6B__lcb.records.jsonl --backend torch
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import train_probes as TP  # noqa: E402  reuse oof_predict / clf_metrics / TorchLR

DEFAULT_FEAT = os.path.expandvars("${SCRATCH_ROOT}/positions")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results", "positions")
LABELS = TP.LABELS


def task_y(task, recs):
    if task == "re":
        return ["re" if r["true_label"] == "runtime_error" else "other"
                for r in recs]
    if task == "t1":
        return [r["true_label"] for r in recs]
    raise ValueError(task)


def say_pred(say_row, labels):
    """5 label first-token logits -> (argmax label, softmax probabilities)."""
    z = say_row - say_row.max()
    p = np.exp(z) / np.exp(z).sum()
    return labels[int(p.argmax())], p


def binary_auc(y, score, pos):
    from sklearn.metrics import roc_auc_score
    yb = [1 if v == pos else 0 for v in y]
    if len(set(yb)) < 2:
        return None
    return float(roc_auc_score(yb, score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--features-dir", default=DEFAULT_FEAT)
    ap.add_argument("--tasks", nargs="+", default=["re", "t1"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--backend", default="torch", choices=["sklearn", "torch"])
    ap.add_argument("--torch-device", default="cuda")
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    TP._BACKEND["name"] = a.backend
    TP._BACKEND["device"] = a.torch_device
    os.makedirs(a.out_dir, exist_ok=True)

    fd = a.features_dir
    X = np.load(os.path.join(fd, f"{a.tag}.positions.f16.npy"))
    valid = np.load(os.path.join(fd, f"{a.tag}.posvalid.npy"))
    say = np.load(os.path.join(fd, f"{a.tag}.saylogits.f32.npy"))  # [N,2,5]
    meta = TP.load_jsonl(os.path.join(fd, f"{a.tag}.positions.meta.jsonl"))
    info = json.load(open(os.path.join(fd, f"{a.tag}.positions.info.json")))
    POS, layers = info["positions"], info["layers"]
    recs_full = {r["sample_id"]: r for r in TP.load_jsonl(a.records)}

    # filter: untruncated, has code, and all 9 positions valid, so positions are compared on the same sample set
    keep = []
    for i, m in enumerate(meta):
        r = recs_full[m["sample_id"]]
        if r.get("truncated") or not r["code"].strip():
            continue
        if not valid[i].all():
            continue
        keep.append((i, r))
    idx = np.array([i for i, _ in keep])
    recs = [r for _, r in keep]
    print(f"{a.tag}: {len(meta)} samples, {len(recs)} after filtering "
          f"(truncated {sum(1 for m in meta if recs_full[m['sample_id']].get('truncated'))}, "
          f"invalid positions {sum(1 for i in range(len(meta)) if not valid[i].all())})")
    X = X[idx].astype(np.float32)          # [n, P, L, d]
    say = say[idx]
    groups = [r["group"] for r in recs]
    n, P, L, d = X.shape

    rr_path = os.path.join(fd, f"{a.tag}.ans_rr.f16.npy")
    Xrr = np.load(rr_path)[idx].astype(np.float32) if os.path.exists(rr_path) else None

    result = {"tag": a.tag, "n": len(recs), "positions": POS, "layers": layers,
              "class_dist": {c: sum(1 for r in recs if r["true_label"] == c)
                             for c in LABELS},
              "tasks": {}}

    for task in a.tasks:
        y = task_y(task, recs)
        if len(set(y)) < 2:
            print(f"skipping {task}: single class")
            continue
        classes = sorted(set(y))
        print(f"\n== {task} (classes={classes}) ==")

        # ---- 1. survival curve: position x layer ----
        grid = np.zeros((P, L))
        best_layer = [0] * P
        pos_metrics = []
        pos_proba = {}                       # OOF proba at each position's best layer (for AUC and comparisons)
        for p in range(P):
            per_layer, best, (bpred, bproba, bcls) = TP.layer_sweep(
                X[:, p], y, groups, a.folds)
            grid[p] = [m["macro_f1"] for m in per_layer]
            best_layer[p] = best
            m = TP.clf_metrics(y, list(bpred), bcls, bproba)
            pos_metrics.append(m)
            pos_proba[p] = (bproba, bcls)
            print(f"  {POS[p]:<14} bestL={layers[best]:<3} "
                  f"F1={m['macro_f1']:.3f} AUC={m.get('auc')}")

        t = {"grid_macro_f1": grid.tolist(),
             "best_layer": [layers[b] for b in best_layer],
             "pos_metrics": pos_metrics}

        # ---- 2. transfer matrix (re task only, at the source position's best layer) ----
        if task == "re":
            from sklearn.model_selection import GroupKFold
            from sklearn.metrics import f1_score
            folds = list(GroupKFold(n_splits=a.folds).split(np.zeros(n), y, groups))
            M = np.zeros((P, P))
            for pi in range(P):
                li = best_layer[pi]
                for pj in range(P):
                    pred = np.empty(n, dtype=object)
                    for tr, te in folds:
                        tr_y = [y[k] for k in tr]
                        if len(set(tr_y)) < 2:
                            pred[te] = tr_y[0]
                            continue
                        clf = TP.make_probe()
                        clf.fit(X[tr, pi, li], tr_y)
                        pred[te] = clf.predict(X[te, pj, li])
                    M[pi, pj] = f1_score(y, list(pred), labels=classes,
                                         average="macro", zero_division=0)
            t["transfer_macro_f1"] = M.tolist()
            print("  transfer matrix (rows = training position, columns = test position):")
            print("    " + " ".join(f"{p[:6]:>7}" for p in POS))
            for pi in range(P):
                print(f"    {POS[pi][:6]:<7}" +
                      " ".join(f"{M[pi, pj]:7.3f}" for pj in range(P)))

        # ---- 3. same-position say-know @ ans_pre_label ----
        pans = POS.index("ans_pre_label")
        say0 = say[:, 0]                    # the empty-reasoning prefix variant
        say_lab = [say_pred(s, LABELS)[0] for s in say0]
        say_p = np.stack([say_pred(s, LABELS)[1] for s in say0])
        verbal = [r["predicted_label"] for r in recs]
        if task == "re":
            re_i = LABELS.index("runtime_error")
            proba, cls = pos_proba[pans]
            know_auc = binary_auc(y, proba[:, cls.index("re")], "re")
            say_auc = binary_auc(y, say_p[:, re_i], "re")
            from sklearn.metrics import f1_score
            say_bin = ["re" if l == "runtime_error" else "other" for l in say_lab]
            verb_bin = ["re" if v == "runtime_error" else "other" for v in verbal]
            t["say_know_at_emission"] = {
                "probe_auc": know_auc, "say_logit_auc": say_auc,
                "probe_macro_f1": pos_metrics[pans]["macro_f1"],
                "say_macro_f1": float(f1_score(y, say_bin, labels=classes,
                                               average="macro", zero_division=0)),
                "verbal_record_macro_f1": float(f1_score(
                    y, verb_bin, labels=classes, average="macro", zero_division=0)),
                "say_pred_dist": {c: say_lab.count(c) for c in LABELS},
            }
            print(f"  say-know@emission: probe AUC={know_auc} vs "
                  f"say-logit AUC={say_auc} | say distribution "
                  f"{t['say_know_at_emission']['say_pred_dist']}")

            # ---- 4. rr control ----
            if Xrr is not None:
                sub = ~np.isnan(Xrr[:, 0, 0])
                if sub.sum() > 50 and len(set(np.array(y)[sub])) == 2:
                    ys = [y[k] for k in range(n) if sub[k]]
                    gs = [groups[k] for k in range(n) if sub[k]]
                    li = best_layer[pans]
                    pred, proba_rr, cls_rr, _ = TP.oof_predict(
                        Xrr[sub][:, li], ys, gs, a.folds)
                    m_rr = TP.clf_metrics(ys, list(pred), cls_rr, proba_rr)
                    pred0, proba0, cls0, _ = TP.oof_predict(
                        X[sub][:, pans, li], ys, gs, a.folds)
                    m_0 = TP.clf_metrics(ys, list(pred0), cls0, proba0)
                    say1 = say[sub][:, 1]
                    say1_p = np.stack([say_pred(s, LABELS)[1] for s in say1])
                    t["rr_control"] = {
                        "n": int(sub.sum()),
                        "probe_f1_after_own_reasoning": m_rr["macro_f1"],
                        "probe_f1_empty_reasoning_same_subset": m_0["macro_f1"],
                        "say_auc_after_own_reasoning": binary_auc(
                            ys, say1_p[:, re_i], "re"),
                    }
                    print(f"  rr control (n={int(sub.sum())}): probe F1 "
                          f"{m_0['macro_f1']:.3f} -> {m_rr['macro_f1']:.3f} "
                          f"(after the model's own reasoning)")

        if task == "t1":
            from sklearn.metrics import f1_score
            cls5 = sorted(set(y))
            t["say_know_at_emission_t1"] = {
                "probe_macro_f1": pos_metrics[pans]["macro_f1"],
                "say_macro_f1": float(f1_score(y, say_lab, labels=cls5,
                                               average="macro", zero_division=0)),
                "verbal_record_macro_f1": float(f1_score(
                    y, verbal, labels=cls5, average="macro", zero_division=0)),
            }

        result["tasks"][task] = t

    out = os.path.join(a.out_dir, f"{a.tag}.positions.probe.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
