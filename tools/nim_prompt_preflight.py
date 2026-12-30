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


def repack_batches_by_exact_prompt_tokens(
    batches: list[dict], *, tokenizer: Any, questions: dict, max_prompt_tokens: int,
    batch_prompt_builder: Callable[..., str], messages_builder: Callable[..., list[dict]],
    batch_questions_fn: Callable[[dict, dict], dict] | None = None,
    max_atoms: int = 32,
) -> list[dict]:
    """Create predictable contiguous, cue-scoped partitions under exact token/atom caps."""
    if not batches:
        raise ValueError("Cannot repack an empty evidence batch list.")
    from nim_token_aware_pipeline import MAX_SYNTHESIS_FINDINGS, SCHEMA_VERSION

    source_hashes = {batch.get("source_packet_sha256") for batch in batches}
    if len(source_hashes) != 1 or not next(iter(source_hashes)):
        raise ValueError("Cannot repack batches from different or missing source packets.")
    source_hash = next(iter(source_hashes))
    if not isinstance(max_atoms, int) or isinstance(max_atoms, bool) or max_atoms < 1:
        raise ValueError("The evidence atom ceiling must be a positive integer.")
    provisional_count = len(batches)

    def scoped_questions(batch: dict) -> dict:
        return batch_questions_fn(batch, questions) if batch_questions_fn else questions

    def make_batch(atoms: list[dict], index: int, count: int,
                   max_observations: int = 16) -> dict:
        groups = sorted({str(atom["dependency_group"]) for atom in atoms
                         if atom.get("dependency_group")})
        return {
            "schema_version": SCHEMA_VERSION,
            "batch_index": index,
            "batch_count": count,
            "source_packet_sha256": source_hash,
            "dependency_groups": groups,
            "max_observations": max_observations,
            "atoms": atoms,
        }

    def prompt_tokens(atoms: list[dict]) -> int:
        candidate = make_batch(atoms, max(0, provisional_count - 1), provisional_count)
        prompt = batch_prompt_builder(candidate, scoped_questions(candidate))
        return count_chat_template_tokens(tokenizer, messages_builder(prompt))

    # Keep canonical-reference dependency groups indivisible. Pack adjacent units
    # under exact tokenizer and atom ceilings without model-driven emergency splits.
    units: list[list[dict]] = []
    for base in batches:
        atoms = base.get("atoms")
        if not isinstance(atoms, list) or not atoms:
            raise ValueError(f"Base evidence batch {base.get('batch_index')} has no atoms.")
        index = 0
        while index < len(atoms):
            atom = atoms[index]
            group = atom.get("dependency_group")
            unit = [atom]
            index += 1
            if group:
                while index < len(atoms) and atoms[index].get("dependency_group") == group:
                    unit.append(atoms[index])
                    index += 1
            if len(unit) > max_atoms:
                raise ValueError(
                    f"Canonical evidence dependency group {group!r} exceeds the {max_atoms}-atom ceiling; "
                    "retain that repeated structure inline instead of splitting its references."
                )
            if prompt_tokens(unit) > max_prompt_tokens:
                raise ValueError(f"Evidence unit in base batch {base.get('batch_index')} exceeds the exact prompt-token budget.")
            units.append(unit)

    packed_atoms: list[list[dict]] = []
    current: list[dict] = []
    for unit in units:
        candidate = current + unit
        if len(candidate) <= max_atoms and prompt_tokens(candidate) <= max_prompt_tokens:
            current = candidate
        else:
            if current:
                packed_atoms.append(current)
            if len(unit) > max_atoms or prompt_tokens(unit) > max_prompt_tokens:
                raise ValueError("A prebounded evidence unit exceeds its atom or exact-token budget.")
            current = list(unit)
    if current:
        packed_atoms.append(current)

    exact_batches = []
    final_count = len(packed_atoms)
    if final_count > MAX_SYNTHESIS_FINDINGS:
        raise ValueError(
            f"Exact evidence batch count {final_count} exceeds the global "
            f"{MAX_SYNTHESIS_FINDINGS}-finding synthesis coverage limit."
        )
    max_observations_per_batch = min(
        16, max(1, MAX_SYNTHESIS_FINDINGS // final_count)
    )
    for index, atoms in enumerate(packed_atoms):
        batch = make_batch(atoms, index, final_count, max_observations_per_batch)
        prompt = batch_prompt_builder(batch, scoped_questions(batch))
        tokens = count_chat_template_tokens(tokenizer, messages_builder(prompt))
        if tokens > max_prompt_tokens:
            raise ValueError(
                f"Exact repacked batch {index} uses {tokens} prompt tokens; "
                f"the allowed prompt budget is {max_prompt_tokens}."
            )
        batch["atom_limit"] = max_atoms
        batch["scoped_cue_ids"] = sorted({
            str(item.get("id"))
            for entries in scoped_questions(batch).values() for item in entries
            if isinstance(item, dict) and item.get("id")
        })
        exact_batches.append(batch)
    original_atoms = [atom for item in batches for atom in item.get("atoms", [])]
    packed_stream = [atom for item in exact_batches for atom in item.get("atoms", [])]
    if packed_stream != original_atoms:
        raise ValueError("Cue-scoped partitioning lost, duplicated, or reordered evidence atoms.")
    return exact_batches


def _worst_case_synthesis_payload(batches: list[dict], cue_ids: list[str],
                                  source_packet_sha256: str) -> dict:
    from nim_token_aware_pipeline import build_synthesis_payload

    if not cue_ids:
        raise ValueError("Cannot preflight synthesis without the production cue inventory.")
    batch_results = []
    for batch in batches:
        paths = list(dict.fromkeys(
            tuple(atom.get("path")) for atom in batch.get("atoms", [])
            if isinstance(atom, dict) and isinstance(atom.get("path"), list)
        ))
        if not paths:
            raise ValueError(f"Batch {batch.get('batch_index')} has no source paths.")
        # Only distinct cue/path pairs can coexist within one batch; repeated
        # paths from string fragments are represented in separate batch results.
        # Each exact-repacked batch carries the cue scope that was derived
        # from its own evidence paths. The final synthesis preflight must not
        # invent findings for unrelated cues in every batch: doing so multiplies
        # the worst-case payload by the full global cue inventory and can reject
        # otherwise valid requests before the first NIM call.
        scoped_ids = batch.get("scoped_cue_ids")
        if scoped_ids is None:
            # Compatibility for callers constructing legacy batches directly.
            scoped_ids = cue_ids
        if (not isinstance(scoped_ids, list)
                or any(not isinstance(cue_id, str) or cue_id not in cue_ids
                       for cue_id in scoped_ids)
                or len(scoped_ids) != len(set(scoped_ids))):
            raise ValueError(
                f"Batch {batch.get('batch_index')} has invalid scoped cue IDs for synthesis preflight."
            )
        pairs = [
            (cue_id, list(path))
            for cue_id in scoped_ids
            for path in paths
        ]
        pairs.sort(
            key=lambda pair: len(json.dumps(
                {"cue_id": pair[0], "source_path": pair[1], "observation": "X" * 240},
                ensure_ascii=False, separators=(",", ":")
            )),
            reverse=True,
        )
        max_observations = int(batch.get("max_observations") or 16)
        observations = []
        for observation_index, (cue_id, path) in enumerate(pairs[:max_observations]):
            # Keep every synthetic finding distinct across batches so the
            # synthesis preflight does not collapse legitimate fragment findings
            # that share a source_path but have separate batch provenance.
            suffix = f" batch={batch['batch_index']} finding={observation_index}"
            note = ("X" * (240 - len(suffix))) + suffix
            observations.append({
                "cue_id": cue_id, "source_path": path, "observation": note,
            })
        batch_results.append({
            "batch_index": batch["batch_index"],
            "findings": {"observations": observations},
        })
    return build_synthesis_payload(
        batch_results, cue_ids, source_packet_sha256,
        expected_batch_count=len(batches),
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
    defer_synthesis: bool = False,
) -> dict:
    """Preflight exact production prompts without sending any request to NIM.

    Production may defer synthesis sizing until the actual batch findings exist.
    The pre-batch worst-case payload assumes every batch emits its full observation
    allowance, which can grossly overstate the final request for highly fragmented
    evidence. The actual synthesis request is still counted exactly immediately
    before transport by the caller.
    """
    batch_records = []
    violations = []
    for batch in batches:
        prompt = batch_prompt_builder(batch, questions)
        messages = messages_builder(prompt)
        prompt_tokens = count_chat_template_tokens(tokenizer, messages)
        total = prompt_tokens + batch_completion_tokens
        record = {
            "batch_index": batch["batch_index"],
            "max_observations": batch.get("max_observations", 16),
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

    if defer_synthesis:
        # The exact final payload does not exist until the evidence batches return.
        # Do not reject a valid run using a synthetic all-batches-at-maximum estimate.
        # The production synthesize() callback must exact-token-check the actual
        # serialized findings immediately before the final NIM request.
        synthesis_record = {
            "request_kind": "final_cue_synthesis",
            "status": "deferred_until_actual_batch_findings",
            "payload_basis": "actual synthesis payload is checked immediately before transport",
            "completion_tokens_reserved": synthesis_completion_tokens,
            "configured_request_ceiling": max_request_tokens,
            "passes": None,
        }
    else:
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
