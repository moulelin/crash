"""Extract prompt-end hidden states from the exact cached HF input token ids."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shared_scale import common as C
else:
    from . import common as C


def _atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy", dir=path.parent)
    os.close(fd)
    try:
        np.save(temporary, value)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _model_dimensions(config: Any) -> Tuple[int, int, int | None]:
    text = getattr(config, "text_config", None)
    layers = getattr(config, "num_hidden_layers", None) or getattr(text, "num_hidden_layers", None)
    hidden = getattr(config, "hidden_size", None) or getattr(text, "hidden_size", None)
    context = getattr(config, "max_position_embeddings", None) or getattr(
        text, "max_position_embeddings", None
    )
    if layers is None or hidden is None:
        raise ValueError("cannot infer layer count/hidden size from model config")
    return int(layers), int(hidden), int(context) if context is not None else None


def _batches(rows: Sequence[Dict[str, Any]], batch_size: int, token_budget: int) -> List[List[int]]:
    order = sorted(range(len(rows)), key=lambda index: rows[index]["token_count"])
    batches: List[List[int]] = []
    current: List[int] = []
    for index in order:
        tentative = current + [index]
        max_len = max(rows[value]["token_count"] for value in tentative)
        if current and (len(tentative) > batch_size or max_len * len(tentative) > token_budget):
            batches.append(current)
            current = [index]
        else:
            current = tentative
    if current:
        batches.append(current)
    return batches


def output_paths(tag: str, out_dir: str) -> Tuple[Path, Path, Path]:
    root = Path(out_dir)
    return (
        root / f"{tag}.last.f16.npy",
        root / f"{tag}.meta.jsonl",
        root / f"{tag}.info.json",
    )


def run(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    if args.batch_size < 1 or args.token_budget < 1:
        raise ValueError("batch size and token budget must be positive")
    spec = C.model_spec(args.model_index, args.model_tag)
    manifest_rows, manifest_info = C.load_manifest(args.manifest, require_corrected=True)
    default_cache, _ = C.prompt_cache_paths(spec["tag"], args.prompt_dir)
    cache_path = Path(args.prompt_cache).resolve() if args.prompt_cache else default_cache.resolve()
    cache_rows, cache_info = C.load_prompt_cache(
        cache_path, manifest_rows, manifest_info, spec["model_id"]
    )
    feature_path, meta_path, info_path = output_paths(spec["tag"], args.out_dir)
    if any(path.exists() for path in (feature_path, meta_path, info_path)) and not args.force:
        raise FileExistsError(f"hidden output exists; inspect it or pass --force: {feature_path}")

    import torch
    from transformers import AutoModelForCausalLM, __version__ as transformers_version

    device_map: str | None = args.device_map
    if device_map is None:
        device_map = "auto" if torch.cuda.is_available() else "cpu"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            spec["model_id"], torch_dtype=torch.bfloat16,
            trust_remote_code=True, device_map=device_map,
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            spec["model_id"], torch_dtype=torch.bfloat16,
            trust_remote_code=True, device_map=device_map,
        )
    model.eval()
    n_layers, hidden_size, model_context = _model_dimensions(model.config)
    if model_context is not None and max(row["token_count"] for row in cache_rows) > model_context:
        raise ValueError("cached prompt exceeds the model's configured context length")
    selected_layers = sorted(set(range(0, n_layers + 1, args.layer_stride)) | {n_layers})
    features = np.empty(
        (len(cache_rows), len(selected_layers), hidden_size), dtype=np.float16
    )

    pad_id = cache_info.get("tokenizer", {}).get("pad_token_id")
    if pad_id is None:
        pad_id = getattr(model.config, "pad_token_id", None)
    if pad_id is None:
        pad_id = cache_info.get("tokenizer", {}).get("eos_token_id")
    if isinstance(pad_id, list):
        pad_id = pad_id[0]
    if pad_id is None:
        raise ValueError("no pad/eos token id available for batched HF forward passes")

    device = next(model.parameters()).device
    batches = _batches(cache_rows, args.batch_size, args.token_budget)
    with torch.inference_mode():
        for batch_no, indices in enumerate(batches, 1):
            width = max(cache_rows[index]["token_count"] for index in indices)
            input_ids = torch.full(
                (len(indices), width), int(pad_id), dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (len(indices), width), dtype=torch.long, device=device
            )
            for row_no, index in enumerate(indices):
                ids = cache_rows[index]["input_ids"]
                input_ids[row_no, -len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[row_no, -len(ids):] = 1
            # Explicit positions make a left-padded batch numerically equivalent
            # to forwarding each cached sequence unpadded (positions 0..L-1).
            position_ids = attention_mask.cumsum(dim=-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)
            result = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden_states = result.hidden_states
            if len(hidden_states) != n_layers + 1:
                raise ValueError(
                    f"expected {n_layers + 1} hidden-state tensors, got {len(hidden_states)}"
                )
            for layer_position, layer in enumerate(selected_layers):
                features[indices, layer_position, :] = (
                    hidden_states[layer][:, -1, :].float().cpu().numpy().astype(np.float16)
                )
            del result, hidden_states, input_ids, attention_mask, position_ids
            if batch_no == 1 or batch_no % 20 == 0 or batch_no == len(batches):
                print(f"batch {batch_no}/{len(batches)}", flush=True)

    _atomic_save_npy(feature_path, features)
    meta_rows = [
        {
            "pool_item_id": cached["pool_item_id"],
            "input_ids_sha256": cached["input_ids_sha256"],
            "token_count": cached["token_count"],
        }
        for cached in cache_rows
    ]
    C.atomic_write_jsonl(meta_path, meta_rows)
    info = {
        "schema_version": 1,
        "experiment": "fixed-shared-code-scale",
        "stage": "hidden_extraction",
        "model_index": spec["index"],
        "model_tag": spec["tag"],
        "model_id": spec["model_id"],
        "params_b": spec["params_b"],
        "manifest_file_sha256": manifest_info["manifest_file_sha256"],
        "prompt_cache_file": str(cache_path),
        "prompt_cache_file_sha256": cache_info["prompt_cache_file_sha256"],
        "input_contract": "left-pad cached input_ids; never retokenize",
        "n_items": len(cache_rows),
        "layers": selected_layers,
        "hidden_size": hidden_size,
        "dtype": "float16",
        "pool": "prompt_end_last_token",
        "batch_size": args.batch_size,
        "token_budget": args.token_budget,
        "device_map": device_map,
        "transformers_version": transformers_version,
    }
    C.atomic_write_json(info_path, info)
    return feature_path, meta_path, info_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-index", type=int)
    model.add_argument("--model-tag")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-cache", default=None)
    parser.add_argument("--prompt-dir", default=str(C.DEFAULT_RESULTS_DIR / "prompts"))
    parser.add_argument("--out-dir", default=str(C.DEFAULT_RESULTS_DIR / "hidden"))
    parser.add_argument("--layer-stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=24576)
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    outputs = run(parse_args())
    print("\n".join(str(path) for path in outputs))
