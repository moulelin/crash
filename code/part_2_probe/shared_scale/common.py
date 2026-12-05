"""Shared invariants for the fixed-code scale experiment.

Both vLLM diagnosis and Hugging Face hidden-state extraction read the same
prompt-cache JSONL.  They never independently tokenize a prompt.  This makes
the equality claim auditable at the *input-token-id* level, rather than merely
at the template/string level.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


LABELS: Tuple[str, ...] = (
    "passed",
    "compile_error",
    "runtime_error",
    "wrong_answer",
    "timeout",
)

MODEL_REGISTRY: Tuple[Dict[str, Any], ...] = (
    {"tag": "Qwen_Qwen3-0.6B", "model_id": "Qwen/Qwen3-0.6B", "params_b": 0.6},
    {"tag": "Qwen_Qwen3-1.7B", "model_id": "Qwen/Qwen3-1.7B", "params_b": 1.7},
    {"tag": "Qwen_Qwen3-4B", "model_id": "Qwen/Qwen3-4B", "params_b": 4.0},
    {"tag": "Qwen_Qwen3-8B", "model_id": "Qwen/Qwen3-8B", "params_b": 8.0},
    {"tag": "Qwen_Qwen3-14B", "model_id": "Qwen/Qwen3-14B", "params_b": 14.0},
    {"tag": "Qwen_Qwen3-32B", "model_id": "Qwen/Qwen3-32B", "params_b": 32.0},
    {
        "tag": "meta-llama_Llama-3.2-1B-Instruct",
        "model_id": "meta-llama/Llama-3.2-1B-Instruct",
        "params_b": 1.0,
    },
    {
        "tag": "meta-llama_Llama-3.2-3B-Instruct",
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "params_b": 3.0,
    },
    {
        "tag": "meta-llama_Llama-3.1-8B-Instruct",
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "params_b": 8.0,
    },
    {
        "tag": "meta-llama_Llama-3.3-70B-Instruct",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "params_b": 70.0,
    },
)

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "shared_scale"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: os.PathLike[str] | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Architecture-independent digest of the exact integer token sequence."""
    return sha256_text(canonical_json([int(token_id) for token_id in token_ids]))


def deterministic_key(seed: int, *parts: Any) -> str:
    payload = [int(seed)] + [str(part) for part in parts]
    return sha256_text(canonical_json(payload))


def model_spec(index: int | None = None, tag: str | None = None) -> Dict[str, Any]:
    if (index is None) == (tag is None):
        raise ValueError("give exactly one of model index or model tag")
    if index is not None:
        if index < 0 or index >= len(MODEL_REGISTRY):
            raise ValueError(f"model index must be in [0, {len(MODEL_REGISTRY) - 1}]")
        return dict(MODEL_REGISTRY[index], index=index)
    for idx, spec in enumerate(MODEL_REGISTRY):
        if spec["tag"] == tag:
            return dict(spec, index=idx)
    raise ValueError(f"unknown model tag: {tag}")


def read_jsonl(path: os.PathLike[str] | str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def atomic_write_json(path: os.PathLike[str] | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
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


def atomic_write_jsonl(path: os.PathLike[str] | str, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def manifest_info_path(manifest_path: os.PathLike[str] | str) -> Path:
    path = Path(manifest_path)
    name = path.name
    if name.endswith(".jsonl"):
        name = name[:-len(".jsonl")]
    return path.with_name(name + ".info.json")


def load_manifest(
    manifest_path: os.PathLike[str] | str,
    *,
    require_corrected: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(manifest_path).resolve()
    info_path = manifest_info_path(path)
    if not info_path.is_file():
        raise FileNotFoundError(f"missing manifest info: {info_path}")
    rows = read_jsonl(path)
    with open(info_path, "r", encoding="utf-8") as handle:
        info = json.load(handle)
    actual_hash = sha256_file(path)
    if info.get("manifest_file_sha256") != actual_hash:
        raise ValueError(
            f"manifest hash mismatch: info={info.get('manifest_file_sha256')} actual={actual_hash}"
        )
    if info.get("n_items") != len(rows):
        raise ValueError("manifest row count does not match its info file")
    if require_corrected and not info.get("corrected_labels_verified", False):
        raise ValueError(
            "manifest was built from unverified labels; rebuild from complete "
            "results/relabel_stdio outputs"
        )

    item_ids = [row.get("pool_item_id") for row in rows]
    if any(not isinstance(item_id, str) or not item_id for item_id in item_ids):
        raise ValueError("every manifest row must have a non-empty pool_item_id")
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("duplicate pool_item_id in manifest")
    problems = [(row.get("benchmark"), row.get("problem_id")) for row in rows]
    if len(problems) != len(set(problems)):
        raise ValueError("manifest repeats a problem; shared-pool invariant violated")
    for row in rows:
        if row.get("true_label") not in LABELS:
            raise ValueError(f"invalid manifest label: {row.get('true_label')!r}")
        if not isinstance(row.get("problem"), str) or not isinstance(row.get("code"), str):
            raise ValueError("manifest problem/code fields must be strings")
    return rows, info


def visible_payload(row: Mapping[str, Any]) -> Dict[str, str]:
    """Return the only two fields that may influence a model prompt.

    Origin model, benchmark/source, group, label, sample id, and pool id are
    intentionally absent.  Runners call this function rather than formatting
    manifest rows directly.
    """
    problem = row.get("problem")
    code = row.get("code")
    if not isinstance(problem, str) or not isinstance(code, str):
        raise ValueError("manifest row lacks string problem/code")
    return {"problem": problem, "code": code}


def prompt_cache_paths(tag: str, out_dir: os.PathLike[str] | str | None = None) -> Tuple[Path, Path]:
    root = Path(out_dir) if out_dir is not None else DEFAULT_RESULTS_DIR / "prompts"
    cache = root / f"{tag}.prompts.jsonl"
    return cache, cache.with_name(f"{tag}.prompts.info.json")


def load_prompt_cache(
    cache_path: os.PathLike[str] | str,
    manifest_rows: Sequence[Mapping[str, Any]],
    manifest_info: Mapping[str, Any],
    expected_model_id: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_path = Path(cache_path).resolve()
    info_path = cache_path.with_name(cache_path.name.replace(".jsonl", ".info.json"))
    if not info_path.is_file():
        raise FileNotFoundError(f"missing prompt-cache info: {info_path}")
    rows = read_jsonl(cache_path)
    with open(info_path, "r", encoding="utf-8") as handle:
        info = json.load(handle)
    if info.get("model_id") != expected_model_id:
        raise ValueError(
            f"prompt cache is for {info.get('model_id')!r}, expected {expected_model_id!r}"
        )
    if info.get("manifest_file_sha256") != manifest_info.get("manifest_file_sha256"):
        raise ValueError("prompt cache was built for a different pool manifest")
    if info.get("prompt_cache_file_sha256") != sha256_file(cache_path):
        raise ValueError("prompt-cache file hash mismatch")
    if len(rows) != len(manifest_rows):
        raise ValueError("prompt cache and manifest have different row counts")
    for position, (cached, item) in enumerate(zip(rows, manifest_rows)):
        if cached.get("pool_item_id") != item.get("pool_item_id"):
            raise ValueError(f"prompt cache order mismatch at row {position}")
        ids = cached.get("input_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(v, int) for v in ids):
            raise ValueError(f"invalid input_ids at prompt-cache row {position}")
        if cached.get("input_ids_sha256") != token_ids_sha256(ids):
            raise ValueError(f"token hash mismatch at prompt-cache row {position}")
    return rows, info

