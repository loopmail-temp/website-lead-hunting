"""Batch-local reference contract for bounded NIM evidence extraction.

The model sees opaque references only. Canonical cue IDs and source paths are
resolved locally against the exact batch that produced the request.
"""
from __future__ import annotations


class ReferenceContractError(ValueError):
    """A model response contains missing or unknown batch-local references."""

    def __init__(self, message: str, retry_reason: str, audit_record: dict):
        super().__init__(message)
        self.retry_reason = retry_reason
        self.audit_record = audit_record


def build_batch_reference_contract(batch: dict, questions: dict) -> tuple[dict, dict, dict, dict]:
    """Return a model-safe batch plus exact local cue/source reference maps."""
    atoms = batch.get("atoms")
    if not isinstance(atoms, list):
        raise ValueError("Evidence batch atoms must be an array.")
    sub_path = batch.get("sub_batch_path") or []
    scope = f"{int(batch.get('batch_index') or 0):03d}_" + (
        "_".join(str(part) for part in sub_path) if sub_path else "r"
    )
    source_map = {}
    model_atoms = []
    for index, atom in enumerate(atoms):
        if not isinstance(atom, dict) or not isinstance(atom.get("path"), list):
            raise ValueError("Evidence atom is missing its canonical source path.")
        source_ref = f"s{scope}_{index:03d}"
        source_map[source_ref] = atom["path"]
        model_atom = {key: value for key, value in atom.items() if key != "path"}
        model_atom["source_ref"] = source_ref
        model_atoms.append(model_atom)

    cue_ids = sorted({
        str(item["id"])
        for entries in questions.values()
        for item in entries
        if isinstance(item, dict) and item.get("id")
    })
    cue_map = {f"c{scope}_{index:03d}": cue_id for index, cue_id in enumerate(cue_ids)}
    model_questions = {
        group: [
            {"cue_ref": next(ref for ref, cue_id in cue_map.items() if cue_id == str(item["id"])),
             "question": item["question"]}
            for item in entries
            if isinstance(item, dict) and item.get("id") and "question" in item
        ]
        for group, entries in questions.items()
    }
    model_batch = dict(batch)
    model_batch["atoms"] = model_atoms
    return model_batch, source_map, cue_map, model_questions


def resolve_batch_references(result: dict, source_map: dict, cue_map: dict) -> dict:
    """Resolve model references to canonical IDs/paths; reject every unknown/missing ref."""
    observations = result.get("observations") if isinstance(result, dict) else None
    if not isinstance(observations, list):
        raise ReferenceContractError(
            "Batch analysis must return an observations array.",
            "unknown_cue_id",
            {"reason": "missing_observations_array"},
        )
    resolved = []
    allowed_cue_ids = set(cue_map.values())
    for index, item in enumerate(observations):
        if not isinstance(item, dict):
            raise ReferenceContractError(
                "Batch observation must be an object.", "unknown_cue_id",
                {"reason": "malformed_observation", "observation_index": index},
            )
        cue_ref = item.get("cue_ref")
        source_ref = item.get("source_ref")
        note = item.get("observation")
        # Models occasionally return a canonical cue ID instead of its opaque
        # alias. Accept only IDs explicitly present in this request's cue map.
        if isinstance(cue_ref, str) and cue_ref in cue_map:
            resolved_cue_id = cue_map[cue_ref]
        elif isinstance(cue_ref, str) and cue_ref in allowed_cue_ids:
            resolved_cue_id = cue_ref
        else:
            raise ReferenceContractError(
                "Batch observation contains an unknown cue_ref.", "unknown_cue_id",
                {"reason": "unknown_or_missing_cue_ref", "observation_index": index,
                 "returned_cue_ref": cue_ref},
            )
        if not isinstance(source_ref, str) or source_ref not in source_map:
            raise ReferenceContractError(
                "Batch observation contains a source_ref not grounded in this batch.",
                "source_path not grounded in this batch",
                {"reason": "unknown_or_missing_source_ref", "observation_index": index,
                 "returned_source_ref": source_ref},
            )
        if not isinstance(note, str) or not note.strip():
            raise ReferenceContractError(
                "Batch observation is missing its factual observation.",
                "unknown_cue_id",
                {"reason": "missing_observation_text", "observation_index": index},
            )
        if set(item) != {"cue_ref", "source_ref", "observation"}:
            raise ReferenceContractError(
                "Batch observation contains unexpected fields.", "unknown_cue_id",
                {"reason": "unexpected_observation_fields", "observation_index": index,
                 "returned_fields": sorted(str(key) for key in item)},
            )
        resolved.append({
            "cue_id": resolved_cue_id,
            "source_path": source_map[source_ref],
            "observation": note.strip(),
        })
    return {"observations": resolved}
