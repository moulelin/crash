"""Materialize the model-specific diagnosis prompt token ids once.

This is the single tokenization boundary for the shared-code experiment.  Both
``run_verbal.py`` (vLLM) and ``extract_hidden.py`` (HF Transformers) require the
resulting cache and feed its integer ``input_ids`` directly.  Neither runner is
allowed to reconstruct or tokenize text independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from shared_scale import common as C
else:
    from . import common as C

import prompts as PR


def tokenizer_fingerprint(tokenizer: Any) -> Dict[str, Any]:
    if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
        representation = tokenizer.backend_tokenizer.to_str().encode("utf-8")
        vocab_sha = C.sha256_bytes(representation)
        method = "backend_tokenizer_json"
    else:
        digest = hashlib.sha256()
        for token, token_id in sorted(tokenizer.get_vocab().items()):
            digest.update(C.canonical_json([token, int(token_id)]).encode("utf-8"))
            digest.update(b"\n")
        vocab_sha = digest.hexdigest()
        method = "sorted_vocab"
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    return {
        "class": type(tokenizer).__name__,
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "vocab_size": len(tokenizer),
        "vocab_fingerprint_method": method,
        "vocab_sha256": vocab_sha,
        "chat_template_sha256": C.sha256_text(chat_template),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }


def prepare(args: argparse.Namespace) -> tuple[Path, Path, Dict[str, Any]]:
    spec = C.model_spec(args.model_index, args.model_tag)
    manifest_rows, manifest_info = C.load_manifest(args.manifest, require_corrected=True)
    cache_path, info_path = C.prompt_cache_paths(spec["tag"], args.out_dir)
    if (cache_path.exists() or info_path.exists()) and not args.force:
        raise FileExistsError(f"prompt cache exists; inspect it or pass --force: {cache_path}")
    if args.max_input_tokens < 1:
        raise ValueError("--max-input-tokens must be positive")

    from transformers import AutoTokenizer, __version__ as transformers_version

    tokenizer = AutoTokenizer.from_pretrained(
        spec["model_id"], revision=args.revision, trust_remote_code=True, use_fast=True
    )
    rows = []
    truncated_count = 0
    for manifest_row in manifest_rows:
        payload = C.visible_payload(manifest_row)
        payload_sha = C.sha256_text(C.canonical_json(payload))
        if payload_sha != manifest_row.get("model_visible_payload_sha256"):
            raise ValueError(
                f"model-visible payload hash mismatch for {manifest_row.get('pool_item_id')}"
            )
        # Critically, no manifest metadata is passed to this function.
        prompt = PR.build_diag_prompt(tokenizer, payload["problem"], payload["code"])
        full_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = [int(value) for value in full_ids]
        was_truncated = len(input_ids) > args.max_input_tokens
        if was_truncated:
            # Preserve the response marker and solution-code tail, matching the
            # historical pipeline.  The *post-truncation* sequence is cached and
            # therefore remains exactly identical across vLLM and HF.
            input_ids = input_ids[-args.max_input_tokens:]
            truncated_count += 1
        rows.append({
            "pool_item_id": manifest_row["pool_item_id"],
            "input_ids": input_ids,
            "input_ids_sha256": C.token_ids_sha256(input_ids),
            "token_count": len(input_ids),
            "full_token_count": len(full_ids),
            "left_truncated": was_truncated,
            "prompt_text_sha256": C.sha256_text(prompt),
            "model_visible_payload_sha256": payload_sha,
        })

    C.atomic_write_jsonl(cache_path, rows)
    fingerprint = tokenizer_fingerprint(tokenizer)
    info = {
        "schema_version": 1,
        "experiment": "fixed-shared-code-scale",
        "model_index": spec["index"],
        "model_tag": spec["tag"],
        "model_id": spec["model_id"],
        "model_revision": args.revision,
        "manifest_file": str(Path(args.manifest).resolve()),
        "manifest_file_sha256": manifest_info["manifest_file_sha256"],
        "prompt_cache_file": str(cache_path.resolve()),
        "prompt_cache_file_sha256": C.sha256_file(cache_path),
        "n_items": len(rows),
        "max_input_tokens": args.max_input_tokens,
        "left_truncated_count": truncated_count,
        "add_special_tokens": False,
        "tokenizer": fingerprint,
        "transformers_version": transformers_version,
        "token_identity_contract": (
            "run_verbal.py and extract_hidden.py consume these exact input_ids; "
            "neither stage retokenizes prompt text"
        ),
        "model_visible_fields": ["problem", "code"],
    }
    C.atomic_write_json(info_path, info)
    return cache_path, info_path, info


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-index", type=int)
    model.add_argument("--model-tag")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", default=str(C.DEFAULT_RESULTS_DIR / "prompts"))
    parser.add_argument("--max-input-tokens", type=int, default=15360)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    cache_path, info_path, info = prepare(parse_args(argv))
    print(f"prompt cache: {cache_path}")
    print(f"info:         {info_path}")
    print(f"items={info['n_items']} truncated={info['left_truncated_count']} "
          f"sha256={info['prompt_cache_file_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

