"""Build one fixed, outcome-stratified code pool for all ten main models.

The production default fails closed unless all four inputs are complete outputs
from ``relabel_stdio.py``.  Passing ``--allow-uncorrected-labels`` is intended
only for development/smoke tests; it marks the manifest unsafe and downstream
model runners reject it by default.

Selection invariants:

* candidates come only from Qwen3-8B and Llama-3.1-8B LCB/Codeforces records;
* blank/truncated samples are excluded;
* every (benchmark, problem_id) appears at most once;
* outcome quotas are filled rarest-first, while greedily balancing benchmark,
  generator, and source group with deterministic SHA-256 tie breaking;
* no source/generator metadata is ever part of the model-visible payload.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shared_scale import common as C
else:
    from . import common as C


ORIGINS: Tuple[Tuple[str, str], ...] = (
    ("Qwen_Qwen3-8B", "Qwen/Qwen3-8B"),
    ("meta-llama_Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
)
BENCHMARKS: Tuple[str, ...] = ("lcb", "codeforces")


@dataclass(frozen=True)
class InputSpec:
    origin_tag: str
    origin_model_id: str
    benchmark: str
    basename: str


def input_specs() -> Tuple[InputSpec, ...]:
    return tuple(
        InputSpec(
            origin_tag=tag,
            origin_model_id=model_id,
            benchmark=benchmark,
            basename=f"{tag}__{benchmark}.records.jsonl",
        )
        for tag, model_id in ORIGINS
        for benchmark in BENCHMARKS
    )


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _completed_relabel_summary(record_path: Path) -> Tuple[bool, Path, Dict[str, Any] | None]:
    stem = record_path.name[:-len(".records.jsonl")]
    summary_path = record_path.with_name(stem + ".summary.json")
    if not summary_path.is_file():
        return False, summary_path, None
    summary = _read_json(summary_path)
    output_file = summary.get("output_file")
    output_matches = False
    if isinstance(output_file, str):
        output_matches = Path(output_file).resolve() == record_path.resolve()
    verified = bool(
        summary.get("complete") is True
        and summary.get("rerun_limit") is None
        and output_matches
        and summary.get("failure_precedence")
        == ["runtime_error", "timeout", "wrong_answer", "passed"]
    )
    return verified, summary_path, summary


def resolve_inputs(
    corrected_dir: Path,
    original_dir: Path,
    explicit: Mapping[str, str],
    allow_uncorrected: bool,
) -> List[Tuple[InputSpec, Path, bool, Path | None, Dict[str, Any] | None]]:
    resolved = []
    missing_corrected = []
    for spec in input_specs():
        key = f"{spec.origin_tag}:{spec.benchmark}"
        if key in explicit:
            path = Path(explicit[key]).expanduser().resolve()
        else:
            candidate = (corrected_dir / spec.basename).resolve()
            path = candidate if candidate.is_file() else (original_dir / spec.basename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing input for {key}: {path}")
        verified, summary_path, summary = _completed_relabel_summary(path)
        if not verified and not allow_uncorrected:
            missing_corrected.append((key, path, summary_path))
        resolved.append((spec, path, verified, summary_path if summary_path.is_file() else None, summary))
    if missing_corrected:
        details = "\n".join(
            f"  - {key}: selected {path}; need complete {summary}"
            for key, path, summary in missing_corrected
        )
        raise RuntimeError(
            "refusing to build the production shared pool without verified corrected labels:\n"
            + details
            + "\nRun relabel_stdio.py for these four files, or pass explicit --input "
              "KEY=PATH values.  --allow-uncorrected-labels exists only for smoke tests "
              "and creates a manifest that model runners reject."
        )
    return resolved


def parse_explicit_inputs(values: Sequence[str]) -> Dict[str, str]:
    valid = {f"{spec.origin_tag}:{spec.benchmark}" for spec in input_specs()}
    parsed: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--input must be KEY=PATH, got: {value}")
        key, path = value.split("=", 1)
        if key not in valid:
            raise ValueError(f"unknown input key {key!r}; valid keys: {sorted(valid)}")
        if key in parsed:
            raise ValueError(f"duplicate --input key: {key}")
        parsed[key] = path
    return parsed


def load_candidates(
    resolved: Sequence[Tuple[InputSpec, Path, bool, Path | None, Dict[str, Any] | None]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates: List[Dict[str, Any]] = []
    provenance: List[Dict[str, Any]] = []
    problem_facts: Dict[Tuple[str, str], Tuple[str, str]] = {}
    candidate_ids = set()

    for spec, path, verified, summary_path, summary in resolved:
        rows = C.read_jsonl(path)
        seen_samples = set()
        excluded = collections.Counter()
        for line_no, row in enumerate(rows, 1):
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{path}:{line_no}: missing sample_id")
            if sample_id in seen_samples:
                raise ValueError(f"{path}:{line_no}: duplicate sample_id {sample_id}")
            seen_samples.add(sample_id)
            if row.get("source") != spec.benchmark:
                raise ValueError(
                    f"{path}:{line_no}: source={row.get('source')!r}, expected {spec.benchmark!r}"
                )
            label = row.get("true_label")
            if label not in C.LABELS:
                raise ValueError(f"{path}:{line_no}: invalid true_label={label!r}")
            problem_id = row.get("problem_id")
            group = row.get("group")
            problem = row.get("problem")
            code = row.get("code")
            if not all(isinstance(value, str) and value for value in (problem_id, group, problem)):
                raise ValueError(f"{path}:{line_no}: missing problem_id/group/problem")
            facts_key = (spec.benchmark, problem_id)
            facts = (problem, group)
            if facts_key in problem_facts and problem_facts[facts_key] != facts:
                raise ValueError(
                    f"problem/group mismatch across generators for {spec.benchmark}:{problem_id}"
                )
            problem_facts[facts_key] = facts
            if row.get("truncated"):
                excluded["truncated"] += 1
                continue
            if not isinstance(code, str) or not code.strip():
                excluded["blank_code"] += 1
                continue
            code_sha = C.sha256_text(code)
            candidate_id = C.sha256_text(C.canonical_json({
                "origin": spec.origin_tag,
                "benchmark": spec.benchmark,
                "sample_id": sample_id,
                "problem_id": problem_id,
                "code_sha256": code_sha,
                "true_label": label,
            }))
            if candidate_id in candidate_ids:
                raise ValueError(f"duplicate candidate id in {path}:{line_no}")
            candidate_ids.add(candidate_id)
            candidates.append({
                "candidate_id": candidate_id,
                "origin_tag": spec.origin_tag,
                "origin_model_id": spec.origin_model_id,
                "benchmark": spec.benchmark,
                "problem_id": problem_id,
                "group": group,
                "origin_sample_id": sample_id,
                "true_label": label,
                "problem": problem,
                "code": code,
                "code_sha256": code_sha,
            })
        provenance.append({
            "origin_tag": spec.origin_tag,
            "origin_model_id": spec.origin_model_id,
            "benchmark": spec.benchmark,
            "records_file": str(path.resolve()),
            "records_file_sha256": C.sha256_file(path),
            "record_count": len(rows),
            "eligible_count": len(rows) - sum(excluded.values()),
            "excluded": dict(excluded),
            "corrected_labels_verified": verified,
            "relabel_summary_file": str(summary_path.resolve()) if summary_path else None,
            "relabel_summary_sha256": C.sha256_file(summary_path) if summary_path else None,
            "relabel_changed_count": summary.get("changed_count") if summary else None,
        })
    if not candidates:
        raise ValueError("no eligible shared-pool candidates")
    return candidates, provenance


def _outcome_quotas(target_size: int) -> Dict[str, int]:
    quotient, remainder = divmod(target_size, len(C.LABELS))
    return {
        label: quotient + (1 if index < remainder else 0)
        for index, label in enumerate(C.LABELS)
    }


def _cap_and_redistribute_quotas(
    requested: Mapping[str, int],
    availability: Mapping[str, int],
    seed: int,
) -> Dict[str, int]:
    """Cap infeasible strata and deterministically redistribute their slots."""
    quotas = {
        key: min(int(requested.get(key, 0)), int(availability.get(key, 0)))
        for key in requested
    }
    target = sum(int(value) for value in requested.values())
    while sum(quotas.values()) < target:
        eligible = [key for key in quotas if quotas[key] < int(availability.get(key, 0))]
        if not eligible:
            break
        key = min(
            eligible,
            key=lambda value: (
                quotas[value],
                C.deterministic_key(seed, "quota-redistribution", value),
            ),
        )
        quotas[key] += 1
    return quotas


def _balanced_subquotas(
    total: int,
    categories: Sequence[str],
    availability: Mapping[str, int],
    seed: int,
) -> Dict[str, int]:
    quotient, remainder = divmod(total, len(categories))
    requested = {
        category: quotient + (1 if index < remainder else 0)
        for index, category in enumerate(categories)
    }
    result = _cap_and_redistribute_quotas(requested, availability, seed)
    if sum(result.values()) != total:
        raise ValueError(
            f"stratum has capacity {sum(availability.values())} but needs {total}: {availability}"
        )
    return result


class _Dinic:
    """Small deterministic integral max-flow implementation (stdlib only)."""

    def __init__(self) -> None:
        self.graph: List[List[List[int]]] = []

    def node(self) -> int:
        self.graph.append([])
        return len(self.graph) - 1

    def edge(self, source: int, target: int, capacity: int) -> List[int]:
        forward = [target, len(self.graph[target]), int(capacity), int(capacity)]
        reverse = [source, len(self.graph[source]), 0, 0]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def max_flow(self, source: int, sink: int) -> int:
        flow = 0
        n_nodes = len(self.graph)
        while True:
            level = [-1] * n_nodes
            level[source] = 0
            queue = collections.deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge[2] > 0 and level[edge[0]] < 0:
                        level[edge[0]] = level[node] + 1
                        queue.append(edge[0])
            if level[sink] < 0:
                return flow
            cursor = [0] * n_nodes

            def augment(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while cursor[node] < len(self.graph[node]):
                    edge = self.graph[node][cursor[node]]
                    if edge[2] > 0 and level[node] + 1 == level[edge[0]]:
                        sent = augment(edge[0], min(amount, edge[2]))
                        if sent:
                            edge[2] -= sent
                            self.graph[edge[0]][edge[1]][2] += sent
                            return sent
                    cursor[node] += 1
                return 0

            while True:
                sent = augment(source, 10**9)
                if not sent:
                    break
                flow += sent


def _flow_select(
    candidates: Sequence[Mapping[str, Any]],
    stratum_quotas: Mapping[Tuple[str, ...], int],
    stratum_for_candidate,
    seed: int,
    max_per_group: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Select one candidate per problem under exact stratum/group capacities."""
    network = _Dinic()
    source = network.node()
    sink = network.node()
    stratum_nodes = {stratum: network.node() for stratum in sorted(stratum_quotas)}
    problem_keys = sorted({(c["benchmark"], c["problem_id"]) for c in candidates})
    group_keys = sorted({(c["benchmark"], c["group"]) for c in candidates})
    problem_nodes = {key: network.node() for key in problem_keys}
    group_nodes = {key: network.node() for key in group_keys}

    for stratum in sorted(stratum_nodes):
        network.edge(source, stratum_nodes[stratum], int(stratum_quotas[stratum]))
    problem_group = {}
    for candidate in candidates:
        problem_key = (candidate["benchmark"], candidate["problem_id"])
        group_key = (candidate["benchmark"], candidate["group"])
        if problem_key in problem_group and problem_group[problem_key] != group_key:
            raise ValueError(f"one problem maps to multiple source groups: {problem_key}")
        problem_group[problem_key] = group_key
    for problem_key in problem_keys:
        network.edge(problem_nodes[problem_key], group_nodes[problem_group[problem_key]], 1)
    for group_key in group_keys:
        network.edge(group_nodes[group_key], sink, max_per_group)

    # Multiple k-samples can connect the same stratum to the same problem.  Keep
    # one reproducibly chosen representative; the flow decides only *which
    # problem/stratum*, not which arbitrary duplicate edge happened to be first.
    representatives: Dict[Tuple[Tuple[str, ...], Tuple[str, str]], Mapping[str, Any]] = {}
    for candidate in candidates:
        stratum = tuple(stratum_for_candidate(candidate))
        if stratum not in stratum_nodes:
            continue
        problem_key = (candidate["benchmark"], candidate["problem_id"])
        key = (stratum, problem_key)
        if key not in representatives or C.deterministic_key(
            seed, "representative", candidate["candidate_id"]
        ) < C.deterministic_key(seed, "representative", representatives[key]["candidate_id"]):
            representatives[key] = candidate

    tracked_edges = []
    ordered = sorted(
        representatives.items(),
        key=lambda item: (
            item[0][0],
            C.deterministic_key(seed, "flow-edge", item[1]["candidate_id"]),
        ),
    )
    for (stratum, problem_key), candidate in ordered:
        edge = network.edge(stratum_nodes[stratum], problem_nodes[problem_key], 1)
        tracked_edges.append((edge, candidate))
    flow = network.max_flow(source, sink)
    selected = [dict(candidate) for edge, candidate in tracked_edges if edge[2] == 0]
    if len(selected) != flow:
        raise RuntimeError("internal max-flow selection accounting mismatch")
    return selected, flow


def select_pool(
    candidates: Sequence[Mapping[str, Any]],
    target_size: int,
    seed: int,
    max_per_group: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if target_size < len(C.LABELS):
        raise ValueError(f"target_size must be at least {len(C.LABELS)}")
    if max_per_group < 1:
        raise ValueError("max_per_group must be at least 1")
    unique_problem_count = len({(c["benchmark"], c["problem_id"]) for c in candidates})
    if unique_problem_count < target_size:
        raise ValueError(
            f"only {unique_problem_count} unique problems are available for target_size={target_size}"
        )

    availability = {
        label: len({(c["benchmark"], c["problem_id"])
                    for c in candidates if c["true_label"] == label})
        for label in C.LABELS
    }
    quotas = _cap_and_redistribute_quotas(
        _outcome_quotas(target_size), availability, seed
    )
    if sum(quotas.values()) != target_size:
        raise ValueError(
            f"outcome availability can support only {sum(quotas.values())}/{target_size} rows"
        )

    origin_tags = [origin[0] for origin in ORIGINS]
    origin_quotas: Dict[Tuple[str, str], int] = {}
    origin_availability: Dict[Tuple[str, str], int] = {}
    for label in C.LABELS:
        available_by_origin = {
            origin: len({(c["benchmark"], c["problem_id"]) for c in candidates
                         if c["true_label"] == label and c["origin_tag"] == origin})
            for origin in origin_tags
        }
        for origin, value in available_by_origin.items():
            origin_availability[(label, origin)] = value
        allocated = _balanced_subquotas(
            quotas[label], origin_tags, available_by_origin, seed + C.LABELS.index(label)
        )
        for origin, value in allocated.items():
            origin_quotas[(label, origin)] = value

    requested_origin_quotas = dict(origin_quotas)
    selected, flow = _flow_select(
        candidates,
        origin_quotas,
        lambda candidate: (candidate["true_label"], candidate["origin_tag"]),
        seed,
        max_per_group,
    )
    selection_scheme = "outcome_x_origin_exact_maxflow"
    origin_quota_repairs = []
    # A marginally feasible author quota can be short by one because its only
    # remaining problems were consumed by another stratum.  Move only that
    # unavoidable slot to the other generator *within the same outcome* before
    # considering a wholesale relaxation of generator balance.
    for attempt in range(1, 9):
        if flow == target_size:
            break
        achieved = collections.Counter(
            (candidate["true_label"], candidate["origin_tag"])
            for candidate in selected
        )
        revised = dict(origin_quotas)
        moved = []
        for stratum, quota in sorted(origin_quotas.items()):
            shortfall = quota - achieved[stratum]
            if shortfall <= 0:
                continue
            revised[stratum] -= shortfall
            label, origin = stratum
            alternatives = [
                (label, other) for other in origin_tags
                if other != origin
                and revised[(label, other)] < origin_availability[(label, other)]
            ]
            for _ in range(shortfall):
                alternatives = [
                    value for value in alternatives
                    if revised[value] < origin_availability[value]
                ]
                if not alternatives:
                    revised[stratum] += 1
                    continue
                recipient = min(
                    alternatives,
                    key=lambda value: (
                        revised[value],
                        C.deterministic_key(seed, "origin-quota-repair", attempt, value),
                    ),
                )
                revised[recipient] += 1
                moved.append({
                    "outcome": label,
                    "from_origin": origin,
                    "to_origin": recipient[1],
                    "count": 1,
                })
        if revised == origin_quotas:
            break
        trial_selected, trial_flow = _flow_select(
            candidates,
            revised,
            lambda candidate: (candidate["true_label"], candidate["origin_tag"]),
            seed,
            max_per_group,
        )
        origin_quota_repairs.append({
            "attempt": attempt,
            "previous_flow": flow,
            "new_flow": trial_flow,
            "moves": moved,
        })
        origin_quotas = revised
        selected, flow = trial_selected, trial_flow
        if not moved:
            break
    # Shared-problem conflicts can make otherwise feasible marginal origin
    # quotas jointly infeasible.  Fall back only one level, preserving exact
    # outcome quotas, and record that fact in the manifest.
    if flow != target_size:
        outcome_flow_quotas = {(label,): value for label, value in quotas.items()}
        selected, flow = _flow_select(
            candidates,
            outcome_flow_quotas,
            lambda candidate: (candidate["true_label"],),
            seed,
            max_per_group,
        )
        selection_scheme = "outcome_exact_maxflow_origin_relaxed"
    if flow != target_size:
        selected, flow = _flow_select(
            candidates,
            {("all",): target_size},
            lambda candidate: ("all",),
            seed,
            max_per_group,
        )
        selection_scheme = "size_only_maxflow_outcome_relaxed"
    if flow != target_size:
        raise RuntimeError(
            f"selected {flow}/{target_size} rows under max_per_group={max_per_group}; "
            "increase --max-per-group or lower --size"
        )
    for candidate in selected:
        candidate["selection_phase"] = selection_scheme

    # Deterministic final shuffle prevents label blocks from becoming an execution-order cue.
    selected.sort(key=lambda c: C.deterministic_key(seed, "final-order", c["candidate_id"]))
    output_rows = []
    for position, candidate in enumerate(selected):
        pool_item_id = "shared_" + candidate["candidate_id"][:20]
        row = {
            "manifest_position": position,
            "pool_item_id": pool_item_id,
            "problem_id": candidate["problem_id"],
            "benchmark": candidate["benchmark"],
            "group": candidate["group"],
            "true_label": candidate["true_label"],
            "problem": candidate["problem"],
            "code": candidate["code"],
            "code_sha256": candidate["code_sha256"],
            # Private provenance.  visible_payload() intentionally excludes all of it.
            "origin_generator_tag": candidate["origin_tag"],
            "origin_generator_model_id": candidate["origin_model_id"],
            "origin_sample_id": candidate["origin_sample_id"],
            "candidate_id": candidate["candidate_id"],
            "selection_phase": candidate["selection_phase"],
        }
        row["model_visible_payload_sha256"] = C.sha256_text(C.canonical_json(C.visible_payload(row)))
        output_rows.append(row)

    summary = {
        "target_size": target_size,
        "selected_size": len(output_rows),
        "seed": seed,
        "max_per_group": max_per_group,
        "outcome_quotas": quotas,
        "outcome_origin_quotas": {
            f"{label}:{origin}": value
            for (label, origin), value in origin_quotas.items()
        },
        "requested_outcome_origin_quotas": {
            f"{label}:{origin}": value
            for (label, origin), value in requested_origin_quotas.items()
        },
        "origin_quota_repairs": origin_quota_repairs,
        "selection_scheme": selection_scheme,
        "outcome_unique_problem_availability": availability,
        "outcome_origin_unique_problem_availability": {
            f"{label}:{origin}": value
            for (label, origin), value in origin_availability.items()
        },
        "counts": {
            "outcome": dict(collections.Counter(r["true_label"] for r in output_rows)),
            "benchmark": dict(collections.Counter(r["benchmark"] for r in output_rows)),
            "origin_generator": dict(collections.Counter(
                r["origin_generator_tag"] for r in output_rows
            )),
            "selection_phase": dict(collections.Counter(r["selection_phase"] for r in output_rows)),
            "outcome_by_benchmark": {
                f"{label}:{benchmark}": sum(
                    r["true_label"] == label and r["benchmark"] == benchmark
                    for r in output_rows
                )
                for label in C.LABELS for benchmark in BENCHMARKS
            },
            "outcome_by_origin": {
                f"{label}:{origin[0]}": sum(
                    r["true_label"] == label and r["origin_generator_tag"] == origin[0]
                    for r in output_rows
                )
                for label in C.LABELS for origin in ORIGINS
            },
        },
        "unique_problem_count": len({(r["benchmark"], r["problem_id"]) for r in output_rows}),
        "max_observed_group_count": max(collections.Counter(
            (r["benchmark"], r["group"]) for r in output_rows
        ).values()),
    }
    return output_rows, summary


def build_pool(args: argparse.Namespace) -> Tuple[Path, Path, Dict[str, Any]]:
    explicit = parse_explicit_inputs(args.input)
    resolved = resolve_inputs(
        Path(args.corrected_dir).resolve(),
        Path(args.original_dir).resolve(),
        explicit,
        args.allow_uncorrected_labels,
    )
    candidates, provenance = load_candidates(resolved)
    rows, selection = select_pool(candidates, args.size, args.seed, args.max_per_group)

    output = Path(args.output).resolve()
    info_path = C.manifest_info_path(output)
    if (output.exists() or info_path.exists()) and not args.force:
        raise FileExistsError(f"output exists; inspect it or pass --force: {output}")
    C.atomic_write_jsonl(output, rows)
    corrected = all(item["corrected_labels_verified"] for item in provenance)
    info = {
        "schema_version": 1,
        "experiment": "fixed-shared-code-scale",
        "manifest_file": str(output),
        "manifest_file_sha256": C.sha256_file(output),
        "n_items": len(rows),
        "corrected_labels_verified": corrected,
        "production_ready": corrected,
        "model_visible_fields": ["problem", "code"],
        "private_fields_never_formatted_into_prompts": [
            "origin_generator_tag", "origin_generator_model_id", "origin_sample_id",
            "benchmark", "group", "true_label", "problem_id", "pool_item_id",
        ],
        "input_provenance": provenance,
        "selection": selection,
    }
    C.atomic_write_json(info_path, info)
    return output, info_path, info


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=400, help="fixed pool size (default: 400)")
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument(
        "--max-per-group", type=int, default=5,
        help="cap per benchmark/group (CF contest; LCB problem), default: 5",
    )
    parser.add_argument(
        "--corrected-dir", default=str(here / "results" / "relabel_stdio"),
        help="preferred complete relabel_stdio outputs",
    )
    parser.add_argument(
        "--original-dir", default=str(here / "results" / "records"),
        help="only consulted when corrected output is absent",
    )
    parser.add_argument(
        "--input", action="append", default=[], metavar="KEY=PATH",
        help="override one input; KEY is ORIGIN_TAG:lcb or ORIGIN_TAG:codeforces",
    )
    parser.add_argument(
        "--allow-uncorrected-labels", action="store_true",
        help="development only; downstream runners reject the resulting manifest",
    )
    parser.add_argument(
        "--output", default=str(C.DEFAULT_RESULTS_DIR / "pool" / "shared_pool.jsonl"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.size < 1:
        raise ValueError("--size must be positive")
    output, info_path, info = build_pool(args)
    print(f"manifest: {output}")
    print(f"info:     {info_path}")
    print(f"sha256:   {info['manifest_file_sha256']}")
    print(json.dumps(info["selection"]["counts"], ensure_ascii=False, indent=2, sort_keys=True))
    if not info["production_ready"]:
        print("WARNING: uncorrected-label development manifest; model runners will reject it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
