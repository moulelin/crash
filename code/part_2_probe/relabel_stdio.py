"""Rejudge LCB/Codeforces WA and TL records with suite-level precedence.

The original stdio evaluator returned after the first failing test.  Therefore a
wrong answer (or timeout) on an early test could hide a later, higher-priority
failure.  This script re-executes only records whose old label is
``wrong_answer`` or ``timeout`` using the current sandbox, whose suite-level
precedence is::

    runtime_error > timeout > wrong_answer > passed

Compilation errors are decided before the suite and are not candidates here.
The input records are never modified: complete relabelled JSONL files and a
machine-readable transition summary are written under ``results/relabel_stdio``
by default.

Examples (run from ``code/part_2_probe``)::

    python3 relabel_stdio.py \
      --file results/records/Qwen_Qwen3-8B__lcb.records.jsonl --workers 16

    python3 relabel_stdio.py \
      --file results/records/Qwen_Qwen3-8B__codeforces.records.jsonl \
      --workers 32 --force

For a small end-to-end check, ``--max-rerun`` limits the number of candidates.
Such output is clearly marked incomplete in its filename and summary.
"""

from __future__ import print_function

import argparse
import collections
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


HERE = os.path.abspath(os.path.dirname(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, ".."))
COMMON_DIR = os.path.join(CODE_DIR, "part_1", "common")
DEFAULT_RECORD_DIR = os.path.join(HERE, "results", "records")
DEFAULT_OUTPUT_DIR = os.path.join(HERE, "results", "relabel_stdio")
DEFAULT_LCB_PATH = os.path.join(CODE_DIR, "datasets_1", "lcb_v6", "test.json")
DEFAULT_CF_PATH = os.path.join(CODE_DIR, "datasets_1", "codeforces_test", "test.parquet")

sys.path.insert(0, COMMON_DIR)
import data_loaders as DS  # noqa: E402
import sandbox as SB  # noqa: E402


RERUN_LABELS = frozenset(("wrong_answer", "timeout"))
STDIO_DATASETS = frozenset(("lcb", "codeforces"))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except Exception as exc:
                raise ValueError("{}:{} is not valid JSON: {}".format(path, line_no, exc))
            if not isinstance(record, dict):
                raise ValueError("{}:{} is not a JSON object".format(path, line_no))
            records.append(record)
    if not records:
        raise ValueError("records file is empty: {}".format(path))
    return records


def _load_parquet_rows(path):
    """Read a local parquet file without contacting Hugging Face."""
    try:
        import pyarrow.parquet as parquet

        return parquet.read_table(path).to_pylist(), "pyarrow"
    except ImportError as pyarrow_exc:
        try:
            from datasets import load_dataset

            dataset = load_dataset("parquet", data_files={"test": path}, split="test")
            return list(dataset), "datasets"
        except ImportError:
            raise RuntimeError(
                "Codeforces relabelling needs pyarrow or datasets. "
                "On a module-based cluster, run `module load anaconda/2024.02-py311`."
            ) from pyarrow_exc


def _load_codeforces_local(path, max_cases):
    rows, backend = _load_parquet_rows(path)
    items = []
    for row_index, row in enumerate(rows):
        if row.get("input_mode") not in (None, "stdio"):
            continue
        if row.get("interaction_format"):
            continue
        inputs, outputs = DS._cf_collect_tests(row, max_cases=max_cases)
        if not inputs or not outputs:
            continue
        raw_id = row.get("id", row_index)
        items.append({
            "id": ("cf_{}".format(raw_id)).replace("/", "_"),
            "source": "codeforces",
            "problem": DS._cf_problem_text(row),
            "kind": "stdio",
            "inputs": inputs,
            "outputs": outputs,
            "time_limit": float(row.get("time_limit") or 2.0),
            "answer": None,
            "rating": row.get("rating"),
        })
    if not items:
        raise ValueError("no runnable Codeforces problems found in {}".format(path))
    return items, backend


def _infer_dataset(path, records, requested):
    if requested:
        dataset = requested
    else:
        base = os.path.basename(path)
        suffix_matches = [name for name in STDIO_DATASETS
                          if "__{}.records.jsonl".format(name) in base]
        record_sources = set(record.get("source") for record in records)
        record_sources.discard(None)
        if len(suffix_matches) == 1:
            dataset = suffix_matches[0]
        elif len(record_sources) == 1 and next(iter(record_sources)) in STDIO_DATASETS:
            dataset = next(iter(record_sources))
        else:
            raise ValueError(
                "cannot infer one stdio dataset from filename/source; pass --dataset"
            )
    if dataset not in STDIO_DATASETS:
        raise ValueError("unsupported dataset: {}".format(dataset))
    return dataset


def _build_item_map(dataset, lcb_path, codeforces_path, max_cases):
    if dataset == "lcb":
        items = DS.load_lcb(lcb_path)
        backend = "json"
        dataset_path = lcb_path
    else:
        items, backend = _load_codeforces_local(codeforces_path, max_cases)
        dataset_path = codeforces_path

    item_map = {}
    for item in items:
        item_id = item.get("id")
        if not item_id:
            raise ValueError("local dataset contains an item without an id")
        if item_id in item_map:
            raise ValueError("duplicate local problem id: {}".format(item_id))
        if item.get("kind") != "stdio":
            raise ValueError("{} is not a stdio item".format(item_id))
        if not item.get("inputs") or len(item["inputs"]) != len(item.get("outputs") or []):
            raise ValueError("{} has invalid input/output tests".format(item_id))
        item_map[item_id] = item
    return item_map, os.path.abspath(dataset_path), backend


def _validate_mapping(records, item_map, dataset, check_problem_text):
    """Fail closed if records cannot be mapped unambiguously to local tests."""
    missing_ids = []
    wrong_sources = []
    text_mismatches = []
    invalid_labels = []
    missing_code = []
    seen_samples = set()
    duplicate_samples = []
    record_problem_ids = set()

    for index, record in enumerate(records):
        problem_id = record.get("problem_id")
        sample_id = record.get("sample_id")
        record_problem_ids.add(problem_id)
        if problem_id not in item_map:
            missing_ids.append((index, problem_id))
        else:
            if check_problem_text and record.get("problem") != item_map[problem_id]["problem"]:
                text_mismatches.append((index, problem_id))
        if record.get("source") not in (None, dataset):
            wrong_sources.append((index, record.get("source")))
        if record.get("true_label") not in SB.LABELS:
            invalid_labels.append((index, record.get("true_label")))
        if not isinstance(record.get("code"), str):
            missing_code.append(index)
        if sample_id is not None:
            if sample_id in seen_samples:
                duplicate_samples.append(sample_id)
            seen_samples.add(sample_id)

    errors = []
    if missing_ids:
        errors.append("{} unmapped problem ids (first: {})".format(len(missing_ids), missing_ids[:3]))
    if wrong_sources:
        errors.append("{} records have the wrong source (first: {})".format(
            len(wrong_sources), wrong_sources[:3]))
    if text_mismatches:
        errors.append("{} problem-text mismatches (first: {})".format(
            len(text_mismatches), text_mismatches[:3]))
    if invalid_labels:
        errors.append("{} invalid labels (first: {})".format(
            len(invalid_labels), invalid_labels[:3]))
    if missing_code:
        errors.append("{} records have no string code field (first: {})".format(
            len(missing_code), missing_code[:3]))
    if duplicate_samples:
        errors.append("{} duplicate sample ids (first: {})".format(
            len(duplicate_samples), duplicate_samples[:3]))
    if errors:
        raise ValueError("mapping validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "validated": True,
        "problem_text_checked": bool(check_problem_text),
        "record_problem_count": len(record_problem_ids),
        "local_problem_count": len(item_map),
        "unmapped_record_count": 0,
        "problem_text_mismatch_count": 0,
        "duplicate_sample_id_count": 0,
    }


def _run_one(index, sample_id, code, item):
    label = SB.run_code(code, item)
    if label not in SB.LABELS:
        raise RuntimeError("sandbox returned invalid label {!r}".format(label))
    return index, sample_id, label


def _rejudge(records, item_map, workers, max_rerun):
    candidates = [index for index, record in enumerate(records)
                  if record["true_label"] in RERUN_LABELS]
    total_candidates = len(candidates)
    if max_rerun is not None:
        candidates = candidates[:max_rerun]

    results = {}
    if not candidates:
        return results, total_candidates

    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_index = {}
        for index in candidates:
            record = records[index]
            future = executor.submit(
                _run_one,
                index,
                record.get("sample_id"),
                record["code"],
                item_map[record["problem_id"]],
            )
            future_to_index[future] = index

        completed = 0
        try:
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    result_index, sample_id, label = future.result()
                except Exception as exc:
                    record = records[index]
                    raise RuntimeError(
                        "rejudge failed at row {} (sample_id={!r}, problem_id={!r}): {}".format(
                            index, record.get("sample_id"), record.get("problem_id"), exc
                        )
                    ) from exc
                if result_index != index:
                    raise RuntimeError("worker returned the wrong row index")
                results[index] = label
                completed += 1
                if completed == 1 or completed % 100 == 0 or completed == len(candidates):
                    elapsed = max(time.time() - started, 1e-9)
                    print("  rejudged {}/{} ({:.2f}/s)".format(
                        completed, len(candidates), completed / elapsed
                    ), flush=True)
        except BaseException:
            for future in future_to_index:
                future.cancel()
            raise
    return results, total_candidates


def _empty_matrix():
    return {old: {new: 0 for new in SB.LABELS} for old in SB.LABELS}


def _summarize(records, new_labels, candidate_total, rerun_limit):
    old_counts = collections.Counter()
    new_counts = collections.Counter()
    matrix = _empty_matrix()
    rerun_matrix = _empty_matrix()

    for index, record in enumerate(records):
        old = record["true_label"]
        new = new_labels.get(index, old)
        old_counts[old] += 1
        new_counts[new] += 1
        matrix[old][new] += 1
        if index in new_labels:
            rerun_matrix[old][new] += 1

    changed = sum(1 for index, label in new_labels.items()
                  if records[index]["true_label"] != label)
    changed_records = [
        {
            "row_index": index,
            "sample_id": records[index].get("sample_id"),
            "problem_id": records[index].get("problem_id"),
            "old_label": records[index]["true_label"],
            "new_label": label,
        }
        for index, label in sorted(new_labels.items())
        if records[index]["true_label"] != label
    ]
    complete = len(new_labels) == candidate_total
    return {
        "record_count": len(records),
        "candidate_labels": sorted(RERUN_LABELS),
        "candidate_count": candidate_total,
        "rerun_count": len(new_labels),
        "changed_count": changed,
        "changed_records": changed_records,
        "complete": complete,
        "rerun_limit": rerun_limit,
        "old_counts": {label: old_counts[label] for label in SB.LABELS},
        "new_counts": {label: new_counts[label] for label in SB.LABELS},
        "transition_matrix": matrix,
        "rerun_transition_matrix": rerun_matrix,
    }


def _atomic_write_jsonl(path, records, new_labels):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".relabel_stdio_", suffix=".jsonl", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for index, record in enumerate(records):
                output_record = record
                if index in new_labels and new_labels[index] != record["true_label"]:
                    output_record = dict(record)
                    output_record["true_label"] = new_labels[index]
                handle.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _atomic_write_json(path, value):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".relabel_stdio_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _output_paths(input_path, output_dir, max_rerun):
    base = os.path.basename(input_path)
    if not base.endswith(".records.jsonl"):
        raise ValueError("input filename must end with .records.jsonl: {}".format(base))
    stem = base[:-len(".records.jsonl")]
    if max_rerun is None:
        output_name = base
        summary_name = stem + ".summary.json"
    else:
        marker = ".partial-{}".format(max_rerun)
        output_name = stem + marker + ".records.jsonl"
        summary_name = stem + marker + ".summary.json"
    return os.path.join(output_dir, output_name), os.path.join(output_dir, summary_name)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True,
                        help="one original LCB/Codeforces *.records.jsonl file")
    parser.add_argument("--dataset", choices=sorted(STDIO_DATASETS), default=None,
                        help="normally inferred from the filename and record source")
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lcb-path", default=DEFAULT_LCB_PATH)
    parser.add_argument("--codeforces-path", default=DEFAULT_CF_PATH)
    parser.add_argument("--max-cases", type=int, default=40,
                        help="must match the original Codeforces generation setting")
    parser.add_argument("--max-rerun", type=int, default=None,
                        help="smoke-test only; produces an explicitly partial output")
    parser.add_argument("--skip-problem-text-check", action="store_true",
                        help="still validates every problem_id; use only for legacy records")
    parser.add_argument("--force", action="store_true",
                        help="atomically replace an existing relabelled output, never the input")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.max_cases < 1:
        raise ValueError("--max-cases must be at least 1")
    if args.max_rerun is not None and args.max_rerun < 1:
        raise ValueError("--max-rerun must be at least 1")

    input_path = os.path.abspath(args.file)
    output_dir = os.path.abspath(args.output_dir)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(input_path)
    output_path, summary_path = _output_paths(input_path, output_dir, args.max_rerun)
    if os.path.abspath(output_path) == input_path:
        raise ValueError("refusing to overwrite the input records file")
    if not args.force and (os.path.exists(output_path) or os.path.exists(summary_path)):
        raise FileExistsError(
            "output already exists; inspect it or rerun with --force: {}".format(output_path)
        )

    print("input:  {}".format(input_path))
    print("output: {}".format(output_path))
    records = _load_jsonl(input_path)
    dataset = _infer_dataset(input_path, records, args.dataset)
    item_map, dataset_path, parquet_backend = _build_item_map(
        dataset,
        os.path.abspath(args.lcb_path),
        os.path.abspath(args.codeforces_path),
        args.max_cases,
    )
    mapping = _validate_mapping(
        records, item_map, dataset, not args.skip_problem_text_check
    )
    print("dataset: {} ({} local problems via {})".format(
        dataset, len(item_map), parquet_backend
    ))
    print("mapping: {} record problem ids validated; text_check={}".format(
        mapping["record_problem_count"], mapping["problem_text_checked"]
    ))

    started = time.time()
    new_labels, candidate_total = _rejudge(
        records, item_map, args.workers, args.max_rerun
    )
    summary = _summarize(records, new_labels, candidate_total, args.max_rerun)
    summary.update({
        "schema_version": 1,
        "input_file": input_path,
        "output_file": output_path,
        "dataset": dataset,
        "dataset_file": dataset_path,
        "dataset_backend": parquet_backend,
        "max_cases": args.max_cases if dataset == "codeforces" else None,
        "workers": args.workers,
        "failure_precedence": ["runtime_error", "timeout", "wrong_answer", "passed"],
        "mapping_validation": mapping,
        "sandbox_file": os.path.abspath(SB.__file__),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "container_image": os.environ.get("RELABEL_CONTAINER_IMAGE"),
        "container_overlay": os.environ.get("RELABEL_CONTAINER_OVERLAY"),
        "input_sha256": _sha256(input_path),
        "dataset_sha256": _sha256(dataset_path),
        "sandbox_sha256": _sha256(os.path.abspath(SB.__file__)),
        "elapsed_seconds": round(time.time() - started, 3),
    })

    _atomic_write_jsonl(output_path, records, new_labels)
    summary["output_sha256"] = _sha256(output_path)
    _atomic_write_json(summary_path, summary)
    print("changed: {}/{} rerun records".format(
        summary["changed_count"], summary["rerun_count"]
    ))
    print("complete: {} ({} total WA/TL candidates)".format(
        summary["complete"], summary["candidate_count"]
    ))
    print("summary: {}".format(summary_path))
    if not summary["complete"]:
        print("NOTE: this was a partial smoke run; do not use it for analysis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
