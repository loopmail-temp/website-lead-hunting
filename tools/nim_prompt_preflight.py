"""Exact chat-template token preflight for the text-only NIM evidence pipeline."""
from __future__ import annotations

from typing import Any, Callable
from pathlib import Path
import hashlib
import json


def load_nemotron_tokenizer(model_id: str = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"):
    """Load the official tokenizer and its separately published model chat template."""
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    template_path = hf_hub_download(
        repo_id=model_id, filename="chat_template.jinja", revision=revision
    )
    template = Path(template_path).read_text(encoding="utf-8")
    if not template.strip():
        raise ValueError("Official Nemotron chat_template.jinja is empty.")
    tokenizer.chat_template = template
    tokenizer._nim_preflight_metadata = {
        "repository": model_id,
        "revision": revision or Path(template_path).parent.name,
        "chat_template_file": "chat_template.jinja",
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "chat_template_characters": len(template),
    }
    return tokenizer


def count_chat_template_tokens(tokenizer: Any, messages: list[dict]) -> int:
    """Count model tokens and verify the rendered template contains all message text."""
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str):
        raise TypeError("Tokenizer chat template did not return rendered prompt text.")
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and content and content not in rendered:
            raise ValueError("Rendered chat template omitted system/user message content.")
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(token_ids, (list, tuple)):
        # Transformers TokenizersBackend returns BatchEncoding; count input_ids,
        # not the number of fields in the wrapper.
        if hasattr(token_ids, "get"):
            token_ids = token_ids.get("input_ids")
        if token_ids is None:
            raise TypeError("Tokenizer chat template result has no input_ids.")
        if not isinstance(token_ids, (list, tuple)):
            try:
                token_ids = token_ids.tolist()
            except AttributeError as exc:
                raise TypeError("Tokenizer chat template did not return token IDs.") from exc
    if token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError("Tokenizer returned an unexpected multi-row token batch.")
        token_ids = token_ids[0]
    return len(token_ids)


def _worst_case_synthesis_payload(batches: list[dict], cue_ids: list[str],
                                  source_packet_sha256: str) -> dict:
    from nim_token_aware_pipeline import build_synthesis_payload

    if not cue_ids:
        raise ValueError("Cannot preflight synthesis without the production cue inventory.")
    batch_results = []
    for batch in batches:
        paths = [atom.get("path") for atom in batch.get("atoms", [])
                 if isinstance(atom, dict) and isinstance(atom.get("path"), list)]
        if not paths:
            raise ValueError(f"Batch {batch.get('batch_index')} has no source paths.")
        # Select the 16 largest distinct cue/path combinations. Each is a
        # valid source path from this batch and carries the maximum 240-char note.
        pairs = [
            (cue_id, path)
            for cue_id in cue_ids
            for path in paths
        ]
        pairs.sort(
            key=lambda pair: len(json.dumps(
                {"cue_id": pair[0], "source_path": pair[1], "observation": "X" * 240},
                ensure_ascii=False, separators=(",", ":")
            )),
            reverse=True,
        )
        observations = [
            {"cue_id": cue_id, "source_path": path, "observation": "X" * 240}
            for cue_id, path in pairs[:16]
        ]
        batch_results.append({
            "batch_index": batch["batch_index"],
            "findings": {"observations": observations},
        })
    return build_synthesis_payload(
        batch_results, cue_ids, source_packet_sha256
    )


def run_exact_prompt_preflight(
    *,
    tokenizer: Any,
    batches: list[dict],
    questions: dict,
    cue_ids: list[str],
    source_packet_sha256: str,
    cue_prompt_fn: Callable[..., str],
    retry_focus: list,
    max_request_tokens: int,
    batch_completion_tokens: int,
    synthesis_completion_tokens: int,
    batch_prompt_builder: Callable[..., str],
    synthesis_prompt_builder: Callable[..., str],
    messages_builder: Callable[..., list[dict]],
) -> dict:
    """Preflight exact production prompts without sending any request to NIM."""
    batch_records = []
    violations = []
    for batch in batches:
        prompt = batch_prompt_builder(batch, questions)
        messages = messages_builder(prompt)
        prompt_tokens = count_chat_template_tokens(tokenizer, messages)
        total = prompt_tokens + batch_completion_tokens
        record = {
            "batch_index": batch["batch_index"],
            "prompt_tokens_including_chat_template": prompt_tokens,
            "completion_tokens_reserved": batch_completion_tokens,
            "total_request_tokens": total,
            "configured_request_ceiling": max_request_tokens,
            "passes": total <= max_request_tokens,
            "prompt_characters": len(prompt),
            "message_count": len(messages),
            "formatted_messages_sha256": hashlib.sha256(json.dumps(
                messages, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
        }
        batch_records.append(record)
        if not record["passes"]:
            violations.append({
                "request_kind": "evidence_batch_analysis",
                "batch_index": batch["batch_index"],
                "total_request_tokens": total,
                "configured_request_ceiling": max_request_tokens,
            })

    synthesis_input = _worst_case_synthesis_payload(
        batches, cue_ids, source_packet_sha256
    )
    synthesis_prompt = synthesis_prompt_builder(
        synthesis_input, retry_focus, cue_prompt_fn
    )
    synthesis_messages = messages_builder(synthesis_prompt)
    synthesis_prompt_tokens = count_chat_template_tokens(
        tokenizer, synthesis_messages
    )
    synthesis_total = synthesis_prompt_tokens + synthesis_completion_tokens
    synthesis_record = {
        "request_kind": "final_cue_synthesis",
        "payload_basis": "maximum bounded observations: up to 16 per batch, 240 chars each",
        "prompt_tokens_including_chat_template": synthesis_prompt_tokens,
        "completion_tokens_reserved": synthesis_completion_tokens,
        "total_request_tokens": synthesis_total,
        "configured_request_ceiling": max_request_tokens,
        "passes": synthesis_total <= max_request_tokens,
        "prompt_characters": len(synthesis_prompt),
        "message_count": len(synthesis_messages),
        "formatted_messages_sha256": hashlib.sha256(json.dumps(
            synthesis_messages, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
    }
    if not synthesis_record["passes"]:
        violations.append({
            "request_kind": "final_cue_synthesis",
            "total_request_tokens": synthesis_total,
            "configured_request_ceiling": max_request_tokens,
        })

    return {
        "schema_version": "nim-exact-token-preflight-v1",
        "status": "failed_closed" if violations else "passed",
        "tokenizer": {
            **getattr(tokenizer, "_nim_preflight_metadata", {}),
            "repository": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            "class": type(tokenizer).__name__,
            "name_or_path": getattr(tokenizer, "name_or_path", None),
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "revision": (getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
                         or getattr(tokenizer, "_nim_preflight_metadata", {}).get("revision")),
            "chat_template_counting": True,
            "enable_thinking": False,
        },
        "configured_total_request_ceiling": max_request_tokens,
        "batch_completion_allowance": batch_completion_tokens,
        "synthesis_completion_allowance": synthesis_completion_tokens,
        "batch_count": len(batch_records),
        "batches": batch_records,
        "synthesis": synthesis_record,
        "violations": violations,
        "nim_requests_made": 0,
        "image_payloads_sent": False,
    }
