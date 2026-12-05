"""Merge corrected author-code labels with matched-reader verbal predictions."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
READER = "Qwen_Qwen3-8B"
AUTHOR = "meta-llama_Llama-3.1-8B-Instruct"


def load(path):
    return [json.loads(x) for x in path.open(encoding="utf-8")]


for data in ("lcb", "codeforces"):
    base_path = ROOT / "results" / "relabel_stdio" / f"{AUTHOR}__{data}.records.jsonl"
    cross_path = ROOT / "results" / "cross" / f"{READER}__diagnoses__{AUTHOR}__{data}.records.jsonl"
    out_path = ROOT / "results" / "relabel_stdio" / "cross_records" / f"{READER}__{AUTHOR}__{data}.records.jsonl"
    base = load(base_path); cross = {r["sample_id"]: r for r in load(cross_path)}
    if set(cross) != {r["sample_id"] for r in base}:
        raise ValueError(f"sample-id mismatch for {data}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for r in base:
            q = cross[r["sample_id"]]
            z = dict(r)
            z.update({
                "predicted_label": q.get("predicted_label"),
                "confidence": q.get("confidence"),
                "reasoning": q.get("reasoning"),
                "diagnoser": q.get("diagnoser", READER),
                "code_author": q.get("code_author", AUTHOR),
                "self_predicted_label": q.get("self_predicted_label"),
            })
            # Ground truth and executable code always come from corrected base.
            z["true_label"] = r["true_label"]
            z["code"] = r["code"]
            out.write(json.dumps(z, ensure_ascii=False) + "\n")
    print(f"wrote {len(base)} corrected matched-reader rows -> {out_path}")
