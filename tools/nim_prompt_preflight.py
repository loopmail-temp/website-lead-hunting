"""Exact chat-template token preflight for the text-only NIM evidence pipeline."""
from __future__ import annotations

from typing import Any, Callable


def count_chat_template_tokens(tokenizer: Any, messages: list[dict]) -> int:
    """Count model tokens including the model chat template and generation prefix."""
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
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
        # Use the longest actual path and distinct cue IDs to conservatively
        # bound each batch's allowed 16 observations at 240 characters each.
        longest_path = max(paths, key=lambda value: len(str(value)))
        observations = [
            {
                "cue_id": cue_ids[index],
                "source_path": longest_path,
                "observation": "X" * 240,
            }
            for index in range(min(16, len(cue_ids)))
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
            "repository": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            "class": type(tokenizer).__name__,
            "name_or_path": getattr(tokenizer, "name_or_path", None),
            "vocab_size": getattr(tokenizer, "vocab_size", None),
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
