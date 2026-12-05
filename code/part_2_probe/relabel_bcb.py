"""
Re-judge the true_label of BigCodeBench records with the fixed sandbox (no code is regenerated, pure CPU).

Background: the early unittest sandbox had a parsing bug (stdout without a newline, or binary stdout, concatenated onto the
BCB_RESULT marker and was misread as runtime_error), which inflated RE% slightly. This reads the code already stored in records,
reruns it under the current fixed sandbox, and writes true_label back. The original file is backed up to *.prebugfix.bak first.

Once true_label changes, train_probes must be rerun (the probe depends on labels); hidden states do not depend on labels and need no re-extraction.

Usage (inside the container, needs datasets/overlay):
  python3 relabel_bcb.py                      # every *__bigcodebench.records.jsonl
  python3 relabel_bcb.py --models Qwen_Qwen3-14B   # only some (pass MT prefixes)
  python3 relabel_bcb.py --dry-run            # just see how RE% would change, writing nothing
"""
import os
import sys
import json
import glob
import shutil
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "part_1", "common"))
import data_loaders as DS  # noqa: E402
import sandbox as SB       # noqa: E402

REC_DIR = os.path.join(os.path.dirname(__file__), "results", "records")


def _one(args):
    code, item = args
    return SB.run_code(code, item)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=None, help="list of MT prefixes; defaults to every bigcodebench")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--n-data", type=int, default=1140)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    id2item = {it["id"]: it for it in DS.load_dataset_unified("bigcodebench", a.n_data)}

    files = sorted(glob.glob(os.path.join(REC_DIR, "*__bigcodebench.records.jsonl")))
    if a.models:
        files = [f for f in files
                 if any(os.path.basename(f).startswith(m + "__bigcodebench") for m in a.models)]
    if not files:
        print("no matching records found"); return

    LAB = SB.LABELS
    for f in files:
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        idx = [i for i, r in enumerate(recs) if id2item.get(r["problem_id"]) is not None]
        codes = [recs[i]["code"] for i in idx]
        items = [id2item[recs[i]["problem_id"]] for i in idx]
        old = collections.Counter(r["true_label"] for r in recs)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            labs = list(ex.map(_one, zip(codes, items), chunksize=8))

        changed = 0
        new = list(recs)
        for i, lab in zip(idx, labs):
            if recs[i]["true_label"] != lab:
                changed += 1
            recs[i] = dict(recs[i], true_label=lab)
        newc = collections.Counter(r["true_label"] for r in recs)
        n = len(recs)
        name = os.path.basename(f)
        print(f"\n{name} (n={n}, re-judged {len(idx)}, labels changed {changed})")
        print(f"  RE%  {100*old['runtime_error']/n:5.1f} -> {100*newc['runtime_error']/n:5.1f}"
              f"  | WA% {100*old['wrong_answer']/n:5.1f} -> {100*newc['wrong_answer']/n:5.1f}"
              f"  | pass% {100*old['passed']/n:5.1f} -> {100*newc['passed']/n:5.1f}")
        if a.dry_run:
            continue
        bak = f + ".prebugfix.bak"
        if not os.path.exists(bak):
            shutil.copy2(f, bak)
        tmp = f + ".tmp"
        with open(tmp, "w", encoding="utf-8") as out:
            for r in recs:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, f)
        print(f"  written back (backup -> {os.path.basename(bak)})")

    if not a.dry_run:
        print("\nLabels updated. Remember to rerun train_probes, since the probe depends on labels; hidden states need no re-extraction.")


if __name__ == "__main__":
    main()
