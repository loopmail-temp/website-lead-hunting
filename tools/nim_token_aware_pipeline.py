"""Lossless token-budgeted evidence batching and final cue synthesis helpers.

This module has no network dependency. Callers inject analysis/synthesis functions,
which makes partitioning, reconstruction, and orchestration testable offline.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable

SCHEMA_VERSION = "nim-multicall-evidence-v1"
_FRAGMENT_MARKER = object()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def packet_sha256(packet: Any) -> str:
    return hashlib.sha256(_json(packet).encode("utf-8")).hexdigest()


def normalize_json_packet(packet: Any) -> Any:
    """Normalize in-memory values to the exact JSON transport representation.

    JSON object keys are strings on the wire. Numeric mapping keys (for example
    histogram buckets) must be normalized before path partitioning so offline
    reconstruction matches what the provider actually receives.
    """
    return json.loads(json.dumps(packet, ensure_ascii=False, separators=(",", ":")))


def estimate_tokens(value: Any) -> int:
    """Conservative preflight estimate; UTF-8 bytes upper-bound ordinary token counts."""
    encoded = value if isinstance(value, bytes) else (
        value.encode("utf-8") if isinstance(value, str) else _json(value).encode("utf-8")
    )
    return max(1, math.ceil(len(encoded) * 1.15))


def _flatten(value: Any, path: tuple, max_fragment_chars: int, atoms: list,
             dependency_group: str | None = None) -> None:
    # Keep each canonical object and every reference to it in one analysis batch.
    # Otherwise a stateless model call could receive a reference without its value.
    if isinstance(value, dict) and "$evidence_ref" in value:
        atoms.append({"path": list(path), "value": value,
                      "dependency_group": str(value["$evidence_ref"])})
        return
    # Factor evidence bridges are ordinary JSON objects, not indivisible atoms.
    # Recurse through their fields so large captured bridges can be split across
    # token-bounded batches and reconstructed losslessly from their source paths.
    if len(path) == 2 and path[0] == "$canonical_evidence_objects":
        dependency_group = str(path[1])
    if isinstance(value, dict) and value:
        for key, child in value.items():
            _flatten(child, path + (str(key),), max_fragment_chars, atoms, dependency_group)
        return
    if isinstance(value, list) and value:
        for index, child in enumerate(value):
            _flatten(child, path + (index,), max_fragment_chars, atoms, dependency_group)
        return
    if isinstance(value, str) and len(value) > max_fragment_chars:
        pieces = [value[i:i + max_fragment_chars] for i in range(0, len(value), max_fragment_chars)]
        for index, piece in enumerate(pieces):
            atom = {"path": list(path), "fragment_index": index,
                    "fragment_count": len(pieces), "value": piece}
            if dependency_group:
                atom["dependency_group"] = dependency_group
            atoms.append(atom)
        return
    atom = {"path": list(path), "value": value}
    if dependency_group:
        atom["dependency_group"] = dependency_group
    atoms.append(atom)


def partition_evidence_packet(packet: dict, max_tokens: int = 160_000,
                              reserved_tokens: int = 24_000) -> list[dict]:
    """Partition every packet value exactly once under a conservative token budget."""
    if not isinstance(packet, dict):
        raise TypeError("Evidence packet must be a JSON object.")
    # Match the JSON transport representation before deriving paths or hashes.
    # Browser-derived histograms may use integer bucket keys in memory, but JSON
    # object keys are strings; partitioning must not silently change key types.
    packet = normalize_json_packet(packet)
    if max_tokens <= reserved_tokens + 128:
        raise ValueError("Token budget leaves insufficient room after reserved prompt tokens.")
    available = max_tokens - reserved_tokens
    fragment_chars = max(64, int(available / 3))
    atoms: list[dict] = []
    _flatten(packet, (), fragment_chars, atoms)
    if not atoms:
        atoms = [{"path": [], "value": {}}]


    # Canonical evidence references and their canonical values must be present
    # in the same stateless model request. Aggregate every atom with the same
    # dependency_group into one indivisible packing unit, even when the source
    # reference and registry value occur far apart in the original packet.
    units: list[dict] = []
    grouped_units: dict[str, dict] = {}
    for atom in atoms:
        group = atom.get("dependency_group")
        if group:
            unit = grouped_units.get(group)
            if unit is None:
                unit = {"dependency_group": group, "atoms": []}
                grouped_units[group] = unit
                units.append(unit)
            unit["atoms"].append(atom)
        else:
            units.append({"dependency_group": None, "atoms": [atom]})

    # Track serialized batch size incrementally. Re-serializing the entire growing
    # batch for every atom is quadratic and becomes prohibitively expensive for
    # large OCR/DOM packets containing hundreds of thousands of atoms.
    fixed_bytes = len((
        '{"schema_version":"' + SCHEMA_VERSION +
        '","dependency_groups":['
    ).encode("utf-8")) + len('],"atoms":[]} '.strip().encode("utf-8"))
    batches: list[list[dict]] = []
    current: list[dict] = []
    current_atom_bytes = 0
    current_group_bytes = 0
    current_groups: set[str] = set()

    def atom_cost(atom: dict) -> int:
        return len(_json(atom).encode("utf-8"))

    for unit in units:
        unit_atoms = unit["atoms"]
        group = unit.get("dependency_group")
        unit_atom_bytes = sum(atom_cost(atom) for atom in unit_atoms)
        if len(unit_atoms) > 1:
            unit_atom_bytes += len(unit_atoms) - 1
        unit_group_bytes = (
            len(_json(group).encode("utf-8")) + (1 if current_groups else 0)
            if group and group not in current_groups else 0
        )

        candidate_atom_bytes = current_atom_bytes + unit_atom_bytes + (1 if current else 0)
        candidate_group_bytes = current_group_bytes + unit_group_bytes
        candidate_bytes = fixed_bytes + candidate_atom_bytes + candidate_group_bytes
        candidate_tokens = max(1, math.ceil(candidate_bytes * 1.15))
        if candidate_tokens <= available:
            current.extend(unit_atoms)
            current_atom_bytes = candidate_atom_bytes
            current_group_bytes = candidate_group_bytes
            if group:
                current_groups.add(group)
            continue

        if not current:
            if group:
                raise ValueError(
                    f"Canonical evidence dependency group {group} exceeds the available "
                    "per-request token budget; refusing to split its references from its value."
                )
            raise ValueError("A single evidence atom exceeds the available token budget.")

        batches.append(current)
        current = list(unit_atoms)
        current_atom_bytes = unit_atom_bytes - (len(unit_atoms) - 1 if len(unit_atoms) > 1 else 0)
        current_group_bytes = len(_json(group).encode("utf-8")) if group else 0
        current_groups = {group} if group else set()
        single_bytes = fixed_bytes + current_atom_bytes + current_group_bytes
        if max(1, math.ceil(single_bytes * 1.15)) > available:
            if group:
                raise ValueError(
                    f"Canonical evidence dependency group {group} exceeds the available "
                    "per-request token budget; refusing to split its references from its value."
                )
            raise ValueError("A single evidence atom exceeds the available token budget.")
    if current:
        batches.append(current)

    digest = packet_sha256(packet)
    count = len(batches)
    result = []
    for index, batch_atoms in enumerate(batches):
        groups = sorted({atom["dependency_group"] for atom in batch_atoms
                         if atom.get("dependency_group")})
        body = {"schema_version": SCHEMA_VERSION, "batch_index": index,
                "batch_count": count, "source_packet_sha256": digest,
                "dependency_groups": groups, "atoms": batch_atoms}
        body["estimated_prompt_tokens"] = reserved_tokens + estimate_tokens(
            {"schema_version": SCHEMA_VERSION, "dependency_groups": groups,
             "atoms": batch_atoms}
        )
        if body["estimated_prompt_tokens"] > max_tokens:
            raise AssertionError("Internal error: emitted batch exceeds configured token budget.")
        result.append(body)
    return result


def _first_packet_difference(source: Any, restored: Any, path: tuple = ()) -> dict | None:
    """Return the first bounded structural/value difference between two JSON-like packets."""
    if type(source) is not type(restored):
        return {"path": list(path), "kind": "type_mismatch",
                "source_type": type(source).__name__,
                "restored_type": type(restored).__name__,
                "source_value": repr(source)[:240],
                "restored_value": repr(restored)[:240]}
    if isinstance(source, dict):
        source_keys, restored_keys = set(source), set(restored)
        if source_keys != restored_keys:
            return {"path": list(path), "kind": "key_mismatch",
                    "missing_from_restored": sorted(map(str, source_keys - restored_keys))[:20],
                    "unexpected_in_restored": sorted(map(str, restored_keys - source_keys))[:20]}
        for key in source:
            difference = _first_packet_difference(source[key], restored[key], path + (str(key),))
            if difference is not None:
                return difference
        return None
    if isinstance(source, list):
        if len(source) != len(restored):
            return {"path": list(path), "kind": "list_length_mismatch",
                    "source_length": len(source), "restored_length": len(restored)}
        for index, (left, right) in enumerate(zip(source, restored)):
            difference = _first_packet_difference(left, right, path + (index,))
            if difference is not None:
                return difference
        return None
    # NaN is unequal to itself; report it as a value mismatch rather than hiding it.
    if source != restored:
        return {"path": list(path), "kind": "value_mismatch",
                "source_type": type(source).__name__,
                "restored_type": type(restored).__name__,
                "source_value": repr(source)[:240],
                "restored_value": repr(restored)[:240]}
    return None


def reconstruct_evidence_packet(batches: list[dict], source_packet: dict | None = None) -> dict:
    """Rebuild the exact source packet; reject missing, overlapping, or duplicate atoms."""
    if not batches:
        raise ValueError("No evidence batches supplied.")
    expected_count = batches[0].get("batch_count")
    expected_digest = batches[0].get("source_packet_sha256")
    if not isinstance(expected_count, int) or expected_count != len(batches):
        raise ValueError("Evidence batch count is incomplete.")
    by_index = {}
    for batch in batches:
        if batch.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported evidence batch schema.")
        if batch.get("batch_count") != expected_count or batch.get("source_packet_sha256") != expected_digest:
            raise ValueError("Evidence batches do not belong to the same source packet.")
        index = batch.get("batch_index")
        if not isinstance(index, int) or index in by_index or not 0 <= index < expected_count:
            raise ValueError("Duplicate or invalid evidence batch index.")
        by_index[index] = batch
    if sorted(by_index) != list(range(expected_count)):
        raise ValueError("Evidence batch sequence has a gap.")

    grouped = {}
    for index in range(expected_count):
        for atom in by_index[index].get("atoms", []):
            path = tuple(atom.get("path", []))
            if any(not isinstance(part, (str, int)) or isinstance(part, bool) for part in path):
                raise ValueError("Invalid evidence source path.")
            if "fragment_index" in atom:
                key = (path, "fragment")
                group = grouped.setdefault(key, {"count": atom.get("fragment_count"), "parts": {}})
                part_index = atom.get("fragment_index")
                if group["count"] != atom.get("fragment_count") or not isinstance(part_index, int):
                    raise ValueError("Inconsistent evidence string-fragment manifest.")
                if part_index in group["parts"]:
                    raise ValueError("Duplicate evidence string fragment.")
                group["parts"][part_index] = atom.get("value")
            else:
                key = (path, "value")
                if key in grouped:
                    raise ValueError("Duplicate evidence source path.")
                grouped[key] = {"value": atom.get("value")}

    path_values = {}
    for (path, kind), group in grouped.items():
        if kind == "fragment":
            count = group["count"]
            parts = group["parts"]
            if not isinstance(count, int) or count < 1 or sorted(parts) != list(range(count)):
                raise ValueError("Evidence string fragments are incomplete.")
            value = "".join(parts[i] for i in range(count))
        else:
            value = group["value"]
        if path in path_values:
            raise ValueError("Evidence path appears more than once.")
        path_values[path] = value

    tree = {"children": {}, "value": _FRAGMENT_MARKER}

    def insert(path, value):
        node = tree
        for part in path:
            if node["value"] is not _FRAGMENT_MARKER:
                raise ValueError("Overlapping parent/child evidence paths.")
            node = node["children"].setdefault(part, {"children": {}, "value": _FRAGMENT_MARKER})
        if node["children"] or node["value"] is not _FRAGMENT_MARKER:
            raise ValueError("Overlapping or duplicate evidence paths.")
        node["value"] = value

    for path, value in path_values.items():
        if not path:
            if len(path_values) != 1:
                raise ValueError("Root evidence path overlaps other paths.")
            insert(path, value)
        else:
            insert(path, value)

    def render(node):
        if node["value"] is not _FRAGMENT_MARKER:
            return node["value"]
        children = node["children"]
        if not children:
            raise ValueError("Evidence reconstruction encountered an empty node.")
        keys = list(children)
        if all(isinstance(key, int) for key in keys):
            if sorted(keys) != list(range(len(keys))):
                raise ValueError("Evidence list indices are incomplete.")
            return [render(children[i]) for i in range(len(keys))]
        if not all(isinstance(key, str) for key in keys):
            raise ValueError("Evidence path mixes object keys and list indices.")
        return {key: render(child) for key, child in children.items()}

    restored = render(tree)
    restored_digest = packet_sha256(restored) if isinstance(restored, dict) else None
    if not isinstance(restored, dict) or restored_digest != expected_digest:
        diagnostic = (_first_packet_difference(source_packet, restored)
                      if source_packet is not None and isinstance(restored, dict) else None)
        details = {
            "expected_sha256": expected_digest,
            "reconstructed_sha256": restored_digest,
            "first_difference": diagnostic,
        }
        raise ValueError(
            "Reconstructed evidence packet hash does not match the source; "
            + json.dumps(details, ensure_ascii=False, separators=(",", ":"))[:1200]
        )
    return restored


def build_synthesis_payload(batch_results: list[dict], expected_cue_ids: list[str],
                            source_packet_sha256: str) -> dict:
    """Build the compact final-stage input without re-expanding raw evidence."""
    if not batch_results:
        raise ValueError("No batch analysis results available for synthesis.")
    ids = list(expected_cue_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Expected cue inventory contains duplicate IDs.")
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "final_cue_synthesis",
        "source_packet_sha256": source_packet_sha256,
        "expected_cue_ids": ids,
        "batch_count": len(batch_results),
        "batch_results": batch_results,
        "scoring_instruction": (
            "Return cue findings only. Preserve uncertainty and cite exact source view/path "
            "references from the batch findings. Do not calculate a score, change factor "
            "weights, thresholds, eligibility gates, or scoring methodology."
        ),
    }


def validate_synthesis_result(result: dict, expected_cue_ids: list[str]) -> dict:
    """Require one valid, evidence-backed final answer for every production cue."""
    if not isinstance(result, dict):
        raise ValueError("Synthesis result must be a JSON object.")
    answers = result.get("cue_answers")
    evidence = result.get("cue_evidence")
    expected = set(expected_cue_ids)
    if not isinstance(answers, dict) or set(answers) != expected:
        raise ValueError("Synthesis cue answers do not exactly match the production cue inventory.")
    if not isinstance(evidence, dict) or set(evidence) != expected:
        raise ValueError("Synthesis cue evidence does not exactly match the production cue inventory.")
    allowed = {"yes", "no", "not_visible"}
    normalized = {}
    for cue_id in expected_cue_ids:
        choice = str(answers[cue_id]).strip().casefold().replace(" ", "_")
        note = str(evidence[cue_id] or "").strip()
        if choice not in allowed or not note:
            raise ValueError(f"Synthesis cue {cue_id} has an invalid answer or missing evidence.")
        normalized[cue_id] = choice
    if any(key in result for key in ("score", "overall_score", "mean_score", "verdict")):
        raise ValueError("Synthesis stage must not return a score or verdict.")
    validated = dict(result)
    validated["cue_answers"] = normalized
    validated["cue_evidence"] = {
        cue_id: str(evidence[cue_id]).strip() for cue_id in expected_cue_ids
    }
    return validated


def validate_batch_observations(result: dict, batch: dict, expected_cue_ids: list[str],
                                max_observations: int = 16,
                                max_observation_chars: int = 240) -> dict:
    """Validate and compact one batch's bounded, source-grounded observations."""
    if not isinstance(result, dict) or not isinstance(result.get("observations"), list):
        raise ValueError("Batch analysis must return an observations array.")
    observations = result["observations"]
    if len(observations) > max_observations:
        raise ValueError(f"Batch analysis exceeded the {max_observations}-observation output limit.")
    allowed_ids = set(expected_cue_ids)
    allowed_paths = {tuple(atom.get("path", [])) for atom in batch.get("atoms", [])}
    compact = []
    seen = set()
    for item in observations:
        if not isinstance(item, dict):
            raise ValueError("Batch observation must be an object.")
        cue_id = item.get("cue_id")
        path = item.get("source_path")
        note = item.get("observation")
        if cue_id not in allowed_ids or not isinstance(path, list) or tuple(path) not in allowed_paths:
            raise ValueError("Batch observation contains an unknown cue or source path.")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("Batch observation is missing its factual observation.")
        if len(note.strip()) > max_observation_chars:
            raise ValueError(f"Batch observation exceeds {max_observation_chars} characters.")
        identity = (cue_id, tuple(path))
        if identity in seen:
            continue
        seen.add(identity)
        compact.append({"cue_id": cue_id, "source_path": path, "observation": note.strip()})
    return {"observations": compact}


def run_multicall_pipeline(packet: dict, analyze_batch: Callable[[dict], dict],
                           synthesize: Callable[[dict], dict], expected_cue_ids: list[str],
                           max_tokens: int = 160_000, reserved_tokens: int = 24_000) -> dict:
    """Run bounded batch analyses followed by exactly one compact synthesis call."""
    packet = normalize_json_packet(packet)
    batches = partition_evidence_packet(packet, max_tokens, reserved_tokens)
    restored = reconstruct_evidence_packet(batches, source_packet=packet)
    if restored != packet:
        raise AssertionError("Offline evidence reconstruction differs from the source packet.")
    batch_results = []
    for batch in batches:
        result = analyze_batch(batch)
        if not isinstance(result, dict):
            raise ValueError(f"Batch {batch['batch_index']} did not return a JSON object.")
        batch_results.append({"batch_index": batch["batch_index"], "findings": result})
    synthesis_input = build_synthesis_payload(
        batch_results, expected_cue_ids, batches[0]["source_packet_sha256"]
    )
    final = validate_synthesis_result(synthesize(synthesis_input), expected_cue_ids)
    return {"status": "completed", "batch_count": len(batches),
            "source_packet_sha256": batches[0]["source_packet_sha256"],
            "batch_results": batch_results, "synthesis": final}
