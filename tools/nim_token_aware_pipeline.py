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
MAX_SYNTHESIS_FINDINGS = 1024
_FRAGMENT_MARKER = object()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def packet_sha256(packet: Any) -> str:
    return hashlib.sha256(_json(packet).encode("utf-8")).hexdigest()


def assert_lossless_source_reconstruction(reconstructed: Any, expected_source_packet: Any) -> None:
    """Fail closed unless partition reconstruction exactly matches its actual input packet."""
    if (reconstructed != expected_source_packet
            or packet_sha256(reconstructed) != packet_sha256(expected_source_packet)):
        raise ValueError("Evidence batches failed lossless source reconstruction.")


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


def _contains_evidence_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return "$evidence_ref" in value or any(
            _contains_evidence_reference(child) for child in value.values()
        )
    if isinstance(value, list):
        return any(_contains_evidence_reference(child) for child in value)
    return False


def _flatten(value: Any, path: tuple, max_fragment_chars: int, atoms: list,
             dependency_group: str | None = None) -> None:
    # A reference is always its own atom so its canonical dependency remains explicit.
    if isinstance(value, dict) and "$evidence_ref" in value:
        atoms.append({"path": list(path), "value": value,
                      "dependency_group": str(value["$evidence_ref"])})
        return
    if len(path) == 2 and path[0] == "$canonical_evidence_objects":
        dependency_group = str(path[1])

    # Keep bounded records/subtrees intact. This avoids turning every coordinate,
    # OCR word property, and DOM measurement into a separate path-heavy atom.
    # Never absorb a nested canonical reference into an unlabelled parent atom.
    if isinstance(value, (dict, list)) and value:
        encoded = _json(value)
        is_canonical_registry_container = path == ("$canonical_evidence_objects",)
        is_view_inventory_container = path == ("views",)
        if (path and len(encoded) <= max_fragment_chars and not _contains_evidence_reference(value)
                and not is_canonical_registry_container and not is_view_inventory_container):
            atom = {"path": list(path), "value": value}
            if dependency_group:
                atom["dependency_group"] = dependency_group
            atoms.append(atom)
            return
        if isinstance(value, dict):
            for key, child in value.items():
                _flatten(child, path + (str(key),), max_fragment_chars, atoms, dependency_group)
        else:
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

def inline_oversized_canonical_reference_groups(
    packet: dict, *, max_atoms: int = 32, max_tokens: int = 12_288,
    reserved_tokens: int = 1_024,
) -> tuple[dict, dict]:
    """Inline canonical references whose complete dependency group exceeds max_atoms.

    The compact source packet is left untouched. Only groups that cannot remain
    indivisible under the model atom ceiling are expanded at their occurrence
    paths; their canonical registry records are removed from this prompt copy.
    This lets ordinary token/atom partitioning split the inline evidence safely.
    """
    if not isinstance(packet, dict):
        raise TypeError("Evidence packet must be a JSON object.")
    if not isinstance(max_atoms, int) or isinstance(max_atoms, bool) or max_atoms < 1:
        raise ValueError("The evidence atom ceiling must be a positive integer.")
    if max_tokens <= reserved_tokens + 128:
        raise ValueError("Token budget leaves insufficient room after reserved prompt tokens.")

    normalized = normalize_json_packet(packet)
    fragment_chars = max(64, int((max_tokens - reserved_tokens) / 3))
    source_atoms: list[dict] = []
    _flatten(normalized, (), fragment_chars, source_atoms)
    group_counts: dict[str, int] = {}
    for atom in source_atoms:
        group = atom.get("dependency_group")
        if group:
            group = str(group)
            group_counts[group] = group_counts.get(group, 0) + 1

    oversized = sorted(group for group, count in group_counts.items() if count > max_atoms)
    if not oversized:
        return normalized, {
            "status": "not_needed", "max_atoms": max_atoms,
            "oversized_group_ids": [], "expanded_group_ids": [],
        }

    registry = normalized.get("$canonical_evidence_objects")
    if not isinstance(registry, dict):
        raise ValueError("Oversized canonical dependency groups have no evidence registry.")

    expanded_ids: set[str] = set()
    resolved_values: dict[str, Any] = {}

    def resolve_id(canonical_id: str, stack: tuple[str, ...] = ()) -> Any:
        canonical_id = str(canonical_id)
        if canonical_id in stack:
            raise ValueError(f"Cyclic canonical evidence reference: {canonical_id}")
        if canonical_id in resolved_values:
            return resolved_values[canonical_id]
        record = registry.get(canonical_id)
        if not isinstance(record, dict):
            raise ValueError(f"Unresolved canonical evidence reference: {canonical_id}")
        if "value" in record:
            value = record["value"]
        elif "value_json" in record:
            value = json.loads(record["value_json"])
        else:
            raise ValueError(f"Canonical evidence value missing: {canonical_id}")
        expanded_ids.add(canonical_id)

        def resolve_nested(item: Any, nested_stack: tuple[str, ...]) -> Any:
            if isinstance(item, dict) and "$evidence_ref" in item:
                return resolve_id(str(item["$evidence_ref"]), nested_stack)
            if isinstance(item, dict):
                return {key: resolve_nested(child, nested_stack) for key, child in item.items()}
            if isinstance(item, list):
                return [resolve_nested(child, nested_stack) for child in item]
            return item

        resolved = resolve_nested(value, stack + (canonical_id,))
        resolved_values[canonical_id] = resolved
        return resolved

    for canonical_id in oversized:
        resolve_id(canonical_id)

    def expand_occurrences(item: Any) -> Any:
        if isinstance(item, dict) and "$evidence_ref" in item:
            canonical_id = str(item["$evidence_ref"])
            if canonical_id in expanded_ids:
                return json.loads(json.dumps(resolved_values[canonical_id], ensure_ascii=False))
            return {key: expand_occurrences(child) for key, child in item.items()}
        if isinstance(item, dict):
            return {key: expand_occurrences(child) for key, child in item.items()}
        if isinstance(item, list):
            return [expand_occurrences(child) for child in item]
        return item

    expanded_packet = expand_occurrences(normalized)
    remaining_registry = dict(expanded_packet.get("$canonical_evidence_objects") or {})
    for canonical_id in expanded_ids:
        remaining_registry.pop(canonical_id, None)
    if remaining_registry:
        expanded_packet["$canonical_evidence_objects"] = remaining_registry
    else:
        expanded_packet.pop("$canonical_evidence_objects", None)
        expanded_packet.pop("$evidence_reference_format", None)

    # Fail closed if any reference to an expanded group survived or its registry
    # record remains. The subsequent atom-stream reconstruction checks every value.
    def contains_expanded_reference(item: Any) -> bool:
        if isinstance(item, dict):
            if item.get("$evidence_ref") in expanded_ids:
                return True
            return any(contains_expanded_reference(child) for child in item.values())
        if isinstance(item, list):
            return any(contains_expanded_reference(child) for child in item)
        return False

    if contains_expanded_reference(expanded_packet):
        raise ValueError("Canonical inline expansion left a dangling evidence reference.")
    if any(group in remaining_registry for group in expanded_ids):
        raise ValueError("Canonical inline expansion retained a removed registry record.")

    return expanded_packet, {
        "status": "expanded_inline",
        "max_atoms": max_atoms,
        "oversized_group_ids": oversized,
        "original_group_atom_counts": {
            group: group_counts[group] for group in oversized
        },
        "expanded_group_ids": sorted(expanded_ids),
        "canonical_registry_records_removed": len(expanded_ids),
    }

def partition_evidence_packet(packet: dict, max_tokens: int = 160_000,
                              reserved_tokens: int = 24_000) -> list[dict]:
    """Partition every packet value exactly once under a conservative token budget."""
    if not isinstance(packet, dict):
        raise TypeError("Evidence packet must be a JSON object.")
    packet = normalize_json_packet(packet)
    if max_tokens <= reserved_tokens + 128:
        raise ValueError("Token budget leaves insufficient room after reserved prompt tokens.")
    available = max_tokens - reserved_tokens
    fragment_chars = max(64, int(available / 3))
    atoms: list[dict] = []
    _flatten(packet, (), fragment_chars, atoms)
    if not atoms:
        atoms = [{"path": [], "value": {}}]

    fixed_bytes = len(('{"schema_version":"' + SCHEMA_VERSION +
        '","dependency_groups":[').encode("utf-8")) + len('],"atoms":[]}'.encode("utf-8"))

    # Small canonical dependency groups are packed as indivisible units so each
    # reference and its canonical record reach the same stateless model call.
    # Oversized groups retain the established lossless split behavior.
    grouped_atoms: dict[str, list[dict]] = {}
    units: list[tuple[str, Any]] = []
    seen_groups: set[str] = set()
    for atom in atoms:
        group = atom.get("dependency_group")
        if group:
            group = str(group)
            grouped_atoms.setdefault(group, []).append(atom)
            if group not in seen_groups:
                units.append(("group", group))
                seen_groups.add(group)
        else:
            units.append(("atoms", [atom]))

    def atom_cost(atom: dict) -> int:
        return len(_json(atom).encode("utf-8"))

    batches: list[list[dict]] = []
    current: list[dict] = []
    current_atom_bytes = 0
    current_group_bytes = 0
    current_groups: set[str] = set()

    def fits(additions: list[dict]) -> bool:
        atom_bytes = current_atom_bytes
        group_bytes = current_group_bytes
        groups = set(current_groups)
        has_atoms = bool(current)
        for atom in additions:
            group = atom.get("dependency_group")
            atom_bytes += (1 if has_atoms else 0) + atom_cost(atom)
            has_atoms = True
            if group and group not in groups:
                group_bytes += len(_json(group).encode("utf-8")) + (1 if groups else 0)
                groups.add(group)
        candidate_bytes = fixed_bytes + atom_bytes + group_bytes
        return math.ceil(candidate_bytes * 1.15) <= available

    def add(additions: list[dict]) -> None:
        nonlocal current_atom_bytes, current_group_bytes
        for atom in additions:
            group = atom.get("dependency_group")
            current_atom_bytes += (1 if current else 0) + atom_cost(atom)
            if group and group not in current_groups:
                current_group_bytes += len(_json(group).encode("utf-8")) + (1 if current_groups else 0)
                current_groups.add(group)
            current.append(atom)

    def flush() -> None:
        nonlocal current, current_atom_bytes, current_group_bytes, current_groups
        if current:
            batches.append(current)
        current = []
        current_atom_bytes = 0
        current_group_bytes = 0
        current_groups = set()

    for unit_type, payload in units:
        unit = grouped_atoms[payload] if unit_type == "group" else payload
        if fits(unit):
            add(unit)
            continue
        if current:
            flush()
        if fits(unit):
            add(unit)
            continue
        # A dependency group larger than one request is split only at atom
        # boundaries; reconstruction still verifies every original value.
        for atom in unit:
            if not fits([atom]) and current:
                flush()
            if not fits([atom]):
                raise ValueError("A single evidence atom exceeds the available token budget.")
            add([atom])
    flush()

    digest = packet_sha256(packet)
    count = len(batches)
    result = []
    for index, batch_atoms in enumerate(batches):
        groups = sorted({str(atom["dependency_group"]) for atom in batch_atoms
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
def evidence_partition_diagnostics(batches: list[dict]) -> dict:
    """Summarize atom volume, serialized overhead, and canonical dependency groups."""
    group_stats: dict[str, dict] = {}
    batch_atom_counts = []
    batch_serialized_bytes = []
    batch_records = []
    total_atoms = 0
    total_atom_bytes = 0
    grouped_atom_count = 0

    for batch in batches:
        atoms = batch.get("atoms") or []
        atom_bytes = [len(_json(atom).encode("utf-8")) for atom in atoms]
        batch_bytes = sum(atom_bytes)
        batch_atom_counts.append(len(atoms))
        batch_serialized_bytes.append(batch_bytes)
        total_atoms += len(atoms)
        total_atom_bytes += batch_bytes
        batch_groups = set()
        for atom, size in zip(atoms, atom_bytes):
            group = atom.get("dependency_group")
            if not group:
                continue
            group = str(group)
            grouped_atom_count += 1
            batch_groups.add(group)
            item = group_stats.setdefault(group, {
                "dependency_group": group,
                "atom_count": 0,
                "serialized_atom_bytes": 0,
                "batch_indices": [],
            })
            item["atom_count"] += 1
            item["serialized_atom_bytes"] += size
            if batch["batch_index"] not in item["batch_indices"]:
                item["batch_indices"].append(batch["batch_index"])
        batch_records.append({
            "batch_index": batch.get("batch_index"),
            "atom_count": len(atoms),
            "serialized_atom_bytes": batch_bytes,
            "dependency_group_count": len(batch_groups),
            "max_observations": batch.get("max_observations", 16),
        })

    def stats(values):
        ordered = sorted(values)
        if not ordered:
            return {"min": 0, "median": 0, "p90": 0, "max": 0}
        return {
            "min": ordered[0],
            "median": ordered[(len(ordered) - 1) // 2],
            "p90": ordered[min(len(ordered) - 1, math.ceil(len(ordered) * 0.9) - 1)],
            "max": ordered[-1],
        }

    groups = sorted(group_stats.values(),
                    key=lambda item: (-item["atom_count"], -item["serialized_atom_bytes"],
                                      item["dependency_group"]))
    return {
        "batch_count": len(batches),
        "atom_count": total_atoms,
        "serialized_atom_bytes_total": total_atom_bytes,
        "dependency_group_count": len(group_stats),
        "dependency_group_atom_count": grouped_atom_count,
        "ungrouped_atom_count": total_atoms - grouped_atom_count,
        "batch_atom_count_stats": stats(batch_atom_counts),
        "batch_serialized_atom_bytes_stats": stats(batch_serialized_bytes),
        "dependency_groups": groups,
        "batches": batch_records,
    }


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



EVIDENCE_SOURCE_PRECEDENCE = {
    "navigation_interaction": ["functional_interaction", "dom_measurement", "ocr", "cv_measurement", "visual_caption", "other"],
    "visible_text_readability": ["ocr", "dom_measurement", "cv_measurement", "visual_caption", "other"],
    "hero_semantics": ["visual_caption", "ocr", "dom_measurement", "cv_measurement", "other"],
    "image_technical_quality": ["cv_measurement", "resource_audit", "dom_measurement", "ocr", "visual_caption", "other"],
    "layout_geometry": ["dom_measurement", "cv_measurement", "ocr", "visual_caption", "other"],
    "transport_integrity": ["resource_audit", "dom_measurement", "ocr", "cv_measurement", "visual_caption", "other"],
    "design_system": ["dom_measurement", "cv_measurement", "ocr", "visual_caption", "other"],
    "general": ["dom_measurement", "ocr", "cv_measurement", "visual_caption", "other"],
}


def classify_evidence_source(source_path: list) -> str:
    """Classify a locally grounded source path; never infer source type from model text."""
    if not isinstance(source_path, list) or not source_path:
        return "other"
    parts = [str(part).casefold() for part in source_path]
    root, joined = parts[0], ".".join(parts)
    if root in {"interaction_functional_audit", "interaction_evidence", "mobile_navigation_interaction"}:
        return "functional_interaction"
    if root in {"transport_health", "failed_requests", "resource_audit"} or any(
        token in joined for token in ("http_status", "failed_image", "request_failed", "certificate", "tls", "transport")
    ):
        return "resource_audit"
    if root in {"browser_dom_ground_truth", "ocr_structural_checks", "phase1_layout_diagnostics",
                "mobile_layout_geometry", "navigation_quality_evidence"}:
        return "dom_measurement"
    if root == "views":
        if any(token in joined for token in ("ocr", "regional_text", "text_detail", "word_box")):
            return "ocr"
        if any(token in joined for token in ("pixel_metrics", "edge_density", "sharpness", "color_histogram")):
            return "cv_measurement"
        return "dom_measurement"
    if root in {"hero_visual_evidence", "image_evidence_review"}:
        if any(token in joined for token in ("caption", "semantic", "blip")):
            return "visual_caption"
        if any(token in joined for token in ("ocr", "word_box")):
            return "ocr"
        return "cv_measurement"
    if root in {"local_image_asset_evidence", "derived_visual_signals"}:
        return "visual_caption" if any(token in joined for token in ("caption", "semantic", "blip")) else "cv_measurement"
    return "other"


def classify_cue_property(cue_id: str) -> str:
    """Map cue IDs to the property-specific evidence semantics."""
    cue = str(cue_id).casefold()
    # Narrow technical and transport cues must be classified before broad
    # "hero"/"text" substrings in compound cue names.
    if any(token in cue for token in
           ("blurry", "sharpness", "upscale", "image_quality", "image_load",
            "broken_image", "placeholder")):
        return "image_technical_quality"
    if any(token in cue for token in
           ("transport", "http", "https", "tls", "certificate", "resource",
            "bootstrap_integrity")):
        return "transport_integrity"
    if any(token in cue for token in
           ("navigation", "menu", "link", "button", "control", "interaction",
            "tap_target", "click", "functional")):
        return "navigation_interaction"
    if any(token in cue for token in
           ("layout", "overflow", "overlap", "spacing", "responsive", "geometry",
            "mobile", "hierarchy", "clipping")):
        return "layout_geometry"
    if any(token in cue for token in
           ("hero", "photo", "subject", "relevance", "composition", "stock")):
        return "hero_semantics"
    if any(token in cue for token in
           ("readability", "contrast", "text", "heading", "typography", "font",
            "headline", "embedded_text")):
        return "visible_text_readability"
    if any(token in cue for token in
           ("design", "modern", "freshness", "component", "color", "surface",
            "visual_system")):
        return "design_system"
    return "general"

def evidence_precedence_for_cue(cue_id: str) -> list[str]:
    """Return ordered source classes for a cue's property."""
    return list(EVIDENCE_SOURCE_PRECEDENCE[classify_cue_property(cue_id)])

def build_synthesis_payload(batch_results: list[dict], expected_cue_ids: list[str],
                            source_packet_sha256: str, expected_batch_count: int) -> dict:
    """Build a compact, provenance-preserving final-stage input."""
    if not batch_results:
        raise ValueError("No batch analysis results available for synthesis.")
    ids = list(expected_cue_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Expected cue inventory contains duplicate IDs.")
    if not isinstance(expected_batch_count, int) or expected_batch_count < 1:
        raise ValueError("Expected synthesis batch count must be a positive integer.")
    ordered = sorted(batch_results, key=lambda item: item.get("batch_index", -1))
    indexes = [item.get("batch_index") for item in ordered]
    if len(ordered) != expected_batch_count or indexes != list(range(expected_batch_count)):
        raise ValueError("Synthesis input is missing, duplicating, or reordering an evidence batch.")
    compact_results = []
    finding_count = 0
    seen_findings = {}
    for item in ordered:
        findings = item.get("findings")
        observations = findings.get("observations") if isinstance(findings, dict) else None
        if not isinstance(observations, list):
            raise ValueError(f"Batch {item['batch_index']} has no valid observations array.")
        compact_observations = []
        seen_in_batch = {}
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError(f"Batch {item['batch_index']} contains a malformed observation.")
            cue_id = observation.get("cue_id")
            source_path = observation.get("source_path")
            note = observation.get("observation")
            if (cue_id not in ids or not isinstance(source_path, list)
                    or any(not isinstance(part, (str, int)) or isinstance(part, bool)
                           for part in source_path)
                    or not isinstance(note, str) or not note.strip()):
                raise ValueError(f"Batch {item['batch_index']} contains an invalid cue/path/finding.")
            identity = (cue_id, tuple(source_path))
            normalized_note = note.strip()
            # Exact repeats are duplicates. Distinct claims for one grounded path
            # remain explicit same-source conflicts for conservative synthesis.
            same_batch_notes = seen_in_batch.setdefault(identity, set())
            if normalized_note in same_batch_notes:
                continue
            same_batch_notes.add(normalized_note)
            # Across batches, collapse only byte-identical findings.
            prior_notes = seen_findings.setdefault(identity, set())
            if normalized_note in prior_notes:
                continue
            prior_notes.add(normalized_note)
            # Tuple fields are declared once at the payload level, retaining exact
            # source paths while avoiding repeated JSON property-name overhead.
            if finding_count >= MAX_SYNTHESIS_FINDINGS:
                raise ValueError(
                    f"Synthesis payload exceeds global {MAX_SYNTHESIS_FINDINGS}-finding limit."
                )
            source_kind = classify_evidence_source(source_path)
            compact_observations.append([cue_id, source_path, normalized_note, source_kind])
            finding_count += 1
        compact_results.append([item["batch_index"], compact_observations])
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "final_cue_synthesis",
        "source_packet_sha256": source_packet_sha256,
        "expected_cue_ids": ids,
        "finding_fields": ["cue_id", "source_path", "observation", "source_kind"],
        "cue_property_classes": {cue_id: classify_cue_property(cue_id) for cue_id in ids},
        "source_precedence_policy": EVIDENCE_SOURCE_PRECEDENCE,
        "batch_count": len(compact_results),
        "finding_count": finding_count,
        "batch_results": compact_results,
        "scoring_instruction": (
            "Return cue findings only. Preserve uncertainty and cite exact source view/path "
            "references from the batch findings. Do not calculate a score, change factor "
            "weights, thresholds, eligibility gates, or scoring methodology."
        ),
    }
def synthesis_inventory_diagnostics(result: Any, expected_cue_ids: list[str]) -> dict:
    """Return exact, non-evidence-bearing inventory mismatch diagnostics."""
    expected = set(expected_cue_ids)
    answers = result.get("cue_answers") if isinstance(result, dict) else None
    evidence = result.get("cue_evidence") if isinstance(result, dict) else None
    answer_ids = set(answers) if isinstance(answers, dict) else set()
    evidence_ids = set(evidence) if isinstance(evidence, dict) else set()
    duplicate_ids = sorted(set(result.get("_duplicate_cue_ids") or [])) if isinstance(result, dict) else []
    return {
        "expected_count": len(expected_cue_ids),
        "answer_count": len(answer_ids),
        "evidence_count": len(evidence_ids),
        "missing_answer_ids": sorted(expected - answer_ids),
        "unexpected_answer_ids": sorted(answer_ids - expected),
        "missing_evidence_ids": sorted(expected - evidence_ids),
        "unexpected_evidence_ids": sorted(evidence_ids - expected),
        "duplicate_cue_ids": duplicate_ids,
    }


def validate_synthesis_result(result: dict, expected_cue_ids: list[str]) -> dict:
    """Require one valid, evidence-backed final answer for every production cue."""
    if not isinstance(result, dict):
        raise ValueError("Synthesis result must be a JSON object.")
    answers = result.get("cue_answers")
    evidence = result.get("cue_evidence")
    expected = set(expected_cue_ids)
    diagnostics = synthesis_inventory_diagnostics(result, expected_cue_ids)
    if (not isinstance(answers, dict) or not isinstance(evidence, dict)
            or diagnostics["missing_answer_ids"] or diagnostics["unexpected_answer_ids"]
            or diagnostics["missing_evidence_ids"] or diagnostics["unexpected_evidence_ids"]
            or diagnostics["duplicate_cue_ids"]):
        print(json.dumps({"event": "nim_synthesis_cue_inventory_rejected",
                          "diagnostic": diagnostics}, ensure_ascii=False, sort_keys=True), flush=True)
        raise ValueError("Synthesis cue answers/evidence do not exactly match the production cue inventory.")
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


def split_evidence_batch(batch: dict) -> tuple[dict, dict]:
    """Split a batch into two ordered, lossless atom subsets for bounded retries."""
    atoms = batch.get("atoms")
    if not isinstance(atoms, list) or len(atoms) < 2:
        raise ValueError("An oversized evidence batch cannot be split below one atom.")
    midpoint = len(atoms) // 2
    children = []
    for part, subset in enumerate((atoms[:midpoint], atoms[midpoint:])):
        child = dict(batch)
        child["atoms"] = subset
        child["dependency_groups"] = sorted({
            str(atom["dependency_group"]) for atom in subset
            if atom.get("dependency_group")
        })
        child["sub_batch_path"] = list(batch.get("sub_batch_path") or []) + [part]
        child["max_observations"] = int(batch.get("max_observations") or 16)
        children.append(child)
    if children[0]["atoms"] + children[1]["atoms"] != atoms:
        raise AssertionError("Observation-retry split did not preserve atom order and coverage.")
    return children[0], children[1]


def analyze_with_observation_splitting(batch: dict, analyze_once: Callable[[dict], dict],
                                          max_observations: int = 16,
                                          on_split: Callable[[dict, dict, dict], None] | None = None,
                                          expected_cue_ids: list[str] | None = None,
                                          max_split_depth: int = 6) -> dict:
    """Validate each response and retry only bounded, lossless partition failures."""
    try:
        result = analyze_once(batch)
        if expected_cue_ids is not None:
            # The retry boundary owns validation: a returned invalid cue must become
            # a ValueError here, rather than relying on every analyze_once callback
            # to remember to validate. Each recursive child uses the same inventory.
            result = validate_batch_observations(
                result, batch, expected_cue_ids, max_observations=max_observations
            )
        else:
            if not isinstance(result, dict) or not isinstance(result.get("observations"), list):
                raise ValueError("Batch analysis must return an observations array.")
            if len(result["observations"]) > max_observations:
                raise ValueError(
                    f"Batch analysis exceeded the {max_observations}-observation output limit."
                )
        return {"observations": result["observations"]}
    except ValueError as exc:
        error_text = str(exc)
        observation_overflow = "exceeded the" in error_text and "observation output limit" in error_text
        observation_length = "Batch observation exceeds" in error_text and "characters" in error_text
        invalid_cue_id = "unknown cue_id" in error_text
        invalid_source_path = "source_path not grounded in this batch" in error_text
        invalid_schema = "evidence_response_schema_invalid" in error_text
        if not (observation_overflow or observation_length or invalid_cue_id
                or invalid_source_path or invalid_schema):
            raise
        if len(batch.get("atoms") or []) < 2 or len(batch.get("sub_batch_path") or []) >= max_split_depth:
            raise
        left, right = split_evidence_batch(batch)
        if on_split is not None:
            audit_batch = dict(batch)
            audit_batch["split_reason"] = (
                "observation_limit" if observation_overflow else
                "observation_length" if observation_length else
                "unknown_cue_id" if invalid_cue_id else
                "source_path_grounding" if invalid_source_path else
                "response_schema_invalid"
            )
            on_split(audit_batch, left, right)
        merged = []
        seen = {}
        for child in (left, right):
            child_result = analyze_with_observation_splitting(
                child, analyze_once, max_observations=max_observations,
                on_split=on_split, expected_cue_ids=expected_cue_ids,
                max_split_depth=max_split_depth,
            )
            for observation in child_result["observations"]:
                if not isinstance(observation, dict):
                    raise ValueError("Split batch returned a malformed observation.")
                cue_id = observation.get("cue_id")
                path = observation.get("source_path")
                note = observation.get("observation")
                if (not isinstance(cue_id, str) or not isinstance(path, list)
                        or not isinstance(note, str) or not note.strip()):
                    raise ValueError("Split batch returned an invalid cue/path/finding.")
                identity = (cue_id, tuple(path))
                normalized_note = note.strip()
                if normalized_note in seen.setdefault(identity, set()):
                    continue
                seen[identity].add(normalized_note)
                merged.append({
                    "cue_id": cue_id, "source_path": path,
                    "observation": normalized_note,
                })
        return {"observations": merged}


def validate_batch_observations(result: dict, batch: dict, expected_cue_ids: list[str],
                                max_observations: int = 16,
                                max_observation_chars: int = 240) -> dict:
    """Validate and compact one batch's bounded, source-grounded observations."""
    if not isinstance(result, dict) or not isinstance(result.get("observations"), list):
        raise ValueError("Batch analysis must return an observations array.")
    observations = result["observations"]
    allowed_ids = set(expected_cue_ids)
    atoms = batch.get("atoms", [])

    def canonical_grounded_path(path):
        # Exact typed paths always win. A model may stringify a JSON array index
        # despite the prompt; repair only a unique string-digit -> integer-index
        # match. Never coerce object keys to integers, and fail closed if that
        # conversion is ambiguous (for example, both "0" and 0 exist).
        if (not isinstance(path, list) or not path
                or any(not isinstance(part, (str, int)) or isinstance(part, bool)
                       for part in path)):
            return None
        exact = [atom.get("path") for atom in atoms if path == atom.get("path")]
        if exact:
            # Multiple fragments may intentionally share one source path.
            return exact[0]

        def same_except_stringified_indexes(returned, grounded):
            if not isinstance(grounded, list) or len(returned) != len(grounded):
                return False
            for actual, expected in zip(returned, grounded):
                if type(actual) is type(expected) and actual == expected:
                    continue
                if (isinstance(actual, str) and isinstance(expected, int)
                        and not isinstance(expected, bool) and actual == str(expected)):
                    continue
                return False
            return True

        candidates = []
        for atom in atoms:
            candidate = atom.get("path")
            if (same_except_stringified_indexes(path, candidate)
                    and not any(candidate == prior for prior in candidates)):
                candidates.append(candidate)
        return candidates[0] if len(candidates) == 1 else None

    compact = []
    seen = {}
    for item in observations:
        if not isinstance(item, dict):
            raise ValueError("Batch observation must be an object.")
        cue_id = item.get("cue_id")
        path = item.get("source_path")
        note = item.get("observation")
        if cue_id not in allowed_ids:
            raise ValueError("Batch observation contains an unknown cue_id.")
        grounded_path = canonical_grounded_path(path)
        if grounded_path is None:
            similar = []
            if isinstance(path, list):
                for atom in atoms:
                    candidate = atom.get("path")
                    if (isinstance(candidate, list) and len(candidate) == len(path)
                            and sum(a == b or (isinstance(a, str) and isinstance(b, int)
                                               and not isinstance(b, bool) and a == str(b))
                                    for a, b in zip(path, candidate)) >= max(1, len(path) - 1)):
                        similar.append(candidate)
                    if len(similar) >= 8:
                        break
            print(json.dumps({
                "event": "source_path_grounding_rejected",
                "batch_index": batch.get("batch_index"),
                "sub_batch_path": batch.get("sub_batch_path") or [],
                "cue_id": cue_id,
                "returned_source_path": path,
                "returned_component_types": [
                    "integer" if isinstance(part, int) and not isinstance(part, bool)
                    else "string" if isinstance(part, str) else type(part).__name__
                    for part in path
                ] if isinstance(path, list) else type(path).__name__,
                "nearby_atom_paths": similar or [
                    atom.get("path") for atom in atoms[:8]
                ],
            }, ensure_ascii=False), flush=True)
            raise ValueError("Batch observation contains a source_path not grounded in this batch.")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("Batch observation is missing its factual observation.")
        if len(note.strip()) > max_observation_chars:
            raise ValueError(f"Batch observation exceeds {max_observation_chars} characters.")
        path = grounded_path
        identity = (cue_id, tuple(path))
        normalized_note = note.strip()
        notes_for_identity = seen.setdefault(identity, set())
        if normalized_note in notes_for_identity:
            continue
        notes_for_identity.add(normalized_note)
        # Validate every model-returned item, including overflow items, but only
        # retain the first max_observations unique grounded findings.
        if len(compact) < max_observations:
            compact.append({"cue_id": cue_id, "source_path": path, "observation": normalized_note})
    if len(observations) > max_observations:
        print(json.dumps({
            "event": "nim_batch_observation_overflow_clamped",
            "batch_index": batch.get("batch_index"),
            "sub_batch_path": batch.get("sub_batch_path") or [],
            "returned_observation_count": len(observations),
            "retained_observation_count": len(compact),
            "discarded_observation_count": max(0, len(observations) - len(compact)),
            "image_payloads_sent": False,
        }), flush=True)
    return {"observations": compact}


def run_multicall_pipeline(packet: dict, analyze_batch: Callable[[dict], dict],
                           synthesize: Callable[[dict], dict], expected_cue_ids: list[str],
                           max_tokens: int = 160_000, reserved_tokens: int = 24_000,
                           prepared_batches: list[dict] | None = None,
                           repair_synthesis: Callable[[dict, list[str], dict], dict] | None = None) -> dict:
    """Run bounded batch analyses and one optional, missing-cue-only synthesis recovery."""
    packet = normalize_json_packet(packet)
    batches = prepared_batches or partition_evidence_packet(packet, max_tokens, reserved_tokens)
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
        batch_results, expected_cue_ids, batches[0]["source_packet_sha256"],
        expected_batch_count=len(batches),
    )
    raw_final = synthesize(synthesis_input)
    diagnostics = synthesis_inventory_diagnostics(raw_final, expected_cue_ids)
    mismatch = (diagnostics["missing_answer_ids"] or diagnostics["unexpected_answer_ids"]
                or diagnostics["missing_evidence_ids"] or diagnostics["unexpected_evidence_ids"]
                or diagnostics["duplicate_cue_ids"])
    if mismatch:
        recoverable = repair_synthesis is not None
        if recoverable:
            missing_only = (bool(diagnostics["missing_answer_ids"])
                            and not diagnostics["unexpected_answer_ids"]
                            and not diagnostics["unexpected_evidence_ids"]
                            and not diagnostics["duplicate_cue_ids"]
                            and set(diagnostics["missing_evidence_ids"]).issubset(
                                set(diagnostics["missing_answer_ids"])))
            repair_ids = (diagnostics["missing_answer_ids"] if missing_only
                          else list(expected_cue_ids))
            repaired = repair_synthesis(synthesis_input, repair_ids, raw_final)
            if not isinstance(repaired, dict):
                raise ValueError("Synthesis recovery must return a JSON object.")
            repaired_answers = repaired.get("cue_answers")
            repaired_evidence = repaired.get("cue_evidence")
            if (not isinstance(repaired_answers, dict) or not isinstance(repaired_evidence, dict)
                    or set(repaired_answers) != set(repair_ids)
                    or set(repaired_evidence) != set(repair_ids)
                    or repaired.get("_duplicate_cue_ids")):
                print(json.dumps({"event": "nim_synthesis_recovery_rejected",
                                  "repair_cue_ids": repair_ids,
                                  "returned_answer_ids": sorted(repaired_answers) if isinstance(repaired_answers, dict) else [],
                                  "returned_evidence_ids": sorted(repaired_evidence) if isinstance(repaired_evidence, dict) else []},
                                 ensure_ascii=False, sort_keys=True), flush=True)
                raise ValueError("Synthesis recovery did not return exactly the requested cue inventory.")
            raw_final = dict(raw_final)
            if missing_only:
                merged_answers = dict(raw_final.get("cue_answers", {}))
                merged_evidence = dict(raw_final.get("cue_evidence", {}))
                for cue_id in repair_ids:
                    merged_answers.setdefault(cue_id, repaired_answers[cue_id])
                    merged_evidence.setdefault(cue_id, repaired_evidence[cue_id])
                raw_final["cue_answers"] = merged_answers
                raw_final["cue_evidence"] = merged_evidence
            else:
                raw_final["cue_answers"] = repaired_answers
                raw_final["cue_evidence"] = repaired_evidence
                raw_final.pop("_duplicate_cue_ids", None)
            print(json.dumps({"event": "nim_synthesis_recovery_completed",
                              "repair_scope": "missing_only" if missing_only else "full_inventory",
                              "repaired_cue_count": len(repair_ids),
                              "recovery_count": 1}, ensure_ascii=False, sort_keys=True), flush=True)
        else:
            print(json.dumps({"event": "nim_synthesis_recovery_not_attempted",
                              "reason": "mismatch_not_missing_only",
                              "diagnostic": diagnostics}, ensure_ascii=False, sort_keys=True), flush=True)
    final = validate_synthesis_result(raw_final, expected_cue_ids)
    return {"status": "completed", "batch_count": len(batches),
            "source_packet_sha256": batches[0]["source_packet_sha256"],
            "batch_results": batch_results, "synthesis": final}
