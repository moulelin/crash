"""Run verbal diagnosis on a fixed pool using cached prompt token ids (vLLM)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shared_scale import common as C
else:
    from . import common as C

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "part_1" / "common"))
import diagnose as DG


def parse_response(text: str) -> Tuple[str, int, str]:
    try:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        value = json.loads(match.group(0)) if match else {}
    except Exception:
        value = {}
    label = DG.parse_label(str(value.get("prediction", text)))
    try:
        confidence = int(value.get("confidence", -1))
    except Exception:
        confidence = -1
    return label, confidence, str(value.get("reasoning", ""))


def output_paths(tag: str, out_dir: str) -> Tuple[Path, Path]:
    root = Path(out_dir)
    output = root / f"{tag}.verbal.jsonl"
    return output, root / f"{tag}.verbal.info.json"


def run(args: argparse.Namespace) -> Tuple[Path, Path]:
    spec = C.model_spec(args.model_index, args.model_tag)
    manifest_rows, manifest_info = C.load_manifest(args.manifest, require_corrected=True)
    default_cache, _ = C.prompt_cache_paths(spec["tag"], args.prompt_dir)
    cache_path = Path(args.prompt_cache).resolve() if args.prompt_cache else default_cache.resolve()
    cache_rows, cache_info = C.load_prompt_cache(
        cache_path, manifest_rows, manifest_info, spec["model_id"]
    )
    max_prompt = max(row["token_count"] for row in cache_rows)
    if max_prompt + args.max_tokens > args.max_model_len:
        raise ValueError(
            f"cached prompt ({max_prompt}) + diagnosis budget ({args.max_tokens}) exceeds "
            f"--max-model-len={args.max_model_len}; rematerialize with a smaller token cap"
        )

    output, info_path = output_paths(spec["tag"], args.out_dir)
    if (output.exists() or info_path.exists()) and not args.force:
        raise FileExistsError(f"verbal output exists; inspect it or pass --force: {output}")

    from vllm import LLM, SamplingParams, TokensPrompt, __version__ as vllm_version
    try:
        from vllm.sampling_params import StructuredOutputsParams as StructParams
        structured_key = "structured_outputs"
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams as StructParams
        structured_key = "guided_decoding"

    schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "prediction": {"type": "string", "enum": list(C.LABELS)},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["prediction", "confidence"],
    }
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
        **{structured_key: StructParams(json=schema)},
    )
    llm = LLM(
        model=spec["model_id"],
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        dtype="bfloat16",
        seed=args.seed,
    )
    # Only integer token ids enter vLLM.  Private manifest fields never do.
    requests = [TokensPrompt(prompt_token_ids=row["input_ids"]) for row in cache_rows]
    outputs = llm.generate(requests, sampling)
    result_rows = []
    for cached, result in zip(cache_rows, outputs):
        generated = result.outputs[0]
        label, confidence, reasoning = parse_response(generated.text)
        result_rows.append({
            "pool_item_id": cached["pool_item_id"],
            "input_ids_sha256": cached["input_ids_sha256"],
            "predicted_label": label,
            "confidence": confidence,
            "reasoning": reasoning,
            "raw_response": generated.text,
            "finish_reason": generated.finish_reason,
        })
    C.atomic_write_jsonl(output, result_rows)
    info = {
        "schema_version": 1,
        "experiment": "fixed-shared-code-scale",
        "stage": "verbal_diagnosis",
        "model_index": spec["index"],
        "model_tag": spec["tag"],
        "model_id": spec["model_id"],
        "params_b": spec["params_b"],
        "manifest_file_sha256": manifest_info["manifest_file_sha256"],
        "prompt_cache_file": str(cache_path),
        "prompt_cache_file_sha256": cache_info["prompt_cache_file_sha256"],
        "n_items": len(result_rows),
        "sampling": {"temperature": 0.0, "seed": args.seed, "max_tokens": args.max_tokens},
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": args.tp,
        "vllm_version": vllm_version,
        "input_contract": "TokensPrompt(prompt_token_ids=<cached input_ids>)",
        "model_visible_fields": ["problem", "code"],
    }
    C.atomic_write_json(info_path, info)
    return output, info_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-index", type=int)
    model.add_argument("--model-tag")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-cache", default=None)
    parser.add_argument("--prompt-dir", default=str(C.DEFAULT_RESULTS_DIR / "prompts"))
    parser.add_argument("--out-dir", default=str(C.DEFAULT_RESULTS_DIR / "verbal"))
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gpu-mem", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    output, info = run(parse_args())
    print(f"verbal: {output}\ninfo:   {info}")

