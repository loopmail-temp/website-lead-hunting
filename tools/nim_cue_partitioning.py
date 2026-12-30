"""Cue-scoped question selection for compact, provenance-preserving NIM batches."""
from __future__ import annotations


def _segments(pattern: str) -> list[str]:
    return [part for part in str(pattern).replace("[", ".").replace("]", "").split(".") if part]


def source_path_matches_pattern(source_path: list, pattern: str) -> bool:
    """Match canonical path prefixes; '*' matches one path segment."""
    actual = [str(part) for part in source_path]
    expected = _segments(pattern)
    if not actual or not expected:
        return False
    for left, right in zip(actual, expected):
        if right != "*" and left != right:
            return False
    return True


def questions_for_batch(batch: dict, questions: dict, cue_groups: dict, paths_for) -> dict:
    """Keep only cue questions whose mapped source paths intersect this batch."""
    paths = [atom.get("path") for atom in (batch.get("atoms") or [])
             if isinstance(atom, dict) and isinstance(atom.get("path"), list)]
    scoped = {}
    for group, entries in questions.items():
        selected = []
        for item in entries:
            cue_id = str(item.get("id") or "")
            try:
                full_paths, reduced_paths = paths_for(group, cue_id)
                patterns = list(reduced_paths or full_paths)
            except KeyError:
                patterns = []
            if group == "interactions":
                patterns.extend([
                    "factor_evidence.interaction_functional_audit.outcome_classification",
                    "factor_evidence.interaction_functional_audit.viewports",
                ])
            if patterns and any(source_path_matches_pattern(path, pattern)
                                for path in paths for pattern in patterns):
                selected.append(item)
        if selected:
            scoped[group] = selected
    return scoped



def project_packet_for_cues(packet: dict, cue_groups: dict, paths_for,
                            questions: dict | None = None) -> tuple[dict, dict]:
    """Project only cue-mapped evidence paths while retaining source packet auditability."""
    import copy
    import hashlib
    import json

    patterns = set()
    for group, definition in cue_groups.items():
        _, cue_ids = definition
        for cue_id in cue_ids:
            try:
                full_paths, reduced_paths = paths_for(group, cue_id)
            except KeyError:
                continue
            patterns.update(reduced_paths or full_paths)

    # Add only explicitly mapped question paths; never widen freshness cues
    # to entire viewport OCR/DOM collections.
    for group, entries in (questions or {}).items():
        for item in entries:
            cue_id = str(item.get("id") or "")
            try:
                full_paths, reduced_paths = paths_for(group, cue_id)
                patterns.update(reduced_paths or full_paths)
            except KeyError:
                if group == "interactions":
                    patterns.update([
                        "factor_evidence.interaction_functional_audit.outcome_classification",
                        "factor_evidence.interaction_functional_audit.viewports",
                    ])

    # Keep only verified interaction outcomes outside cue-specific mappings.
    if "interactions" in (questions or {}):
        patterns.update([
            "factor_evidence.interaction_functional_audit.outcome_classification",
            "factor_evidence.interaction_functional_audit.viewports",
        ])
    pattern_list = sorted(patterns)
    parsed_patterns = [_segments(item) for item in pattern_list]

    def overlaps(path: list, expected: list) -> bool:
        for actual_part, expected_part in zip(path, expected):
            if expected_part != "*" and str(actual_part) != expected_part:
                return False
        return True

    omitted_paths = []
    retained_leaf_count = 0
    omitted = object()

    def retain(value, path: list):
        nonlocal retained_leaf_count
        candidates = [item for item in parsed_patterns if overlaps(path, item)]
        if not candidates:
            omitted_paths.append(path)
            return omitted
        # A mapped pattern is an ancestor of this node: retain its complete value.
        if any(len(item) <= len(path) for item in candidates):
            retained_leaf_count += 1
            return copy.deepcopy(value)
        if isinstance(value, dict):
            kept = {}
            for key, child in value.items():
                selected = retain(child, path + [str(key)])
                if selected is not omitted:
                    kept[key] = selected
            if kept:
                return kept
        elif isinstance(value, list):
            kept = []
            for index, child in enumerate(value):
                selected = retain(child, path + [str(index)])
                if selected is not omitted:
                    kept.append(selected)
            if kept:
                return kept
        omitted_paths.append(path)
        return omitted

    always_keep = {
        "schema_version", "candidate_id", "business_name", "evidence_mode",
        "transport_health", "capture_view_inventory", "privacy",
        "interpretation_rules", "conditional_retry_focus_factors",
        "screenshots_sent_to_nim", "image_payloads_sent_to_nim",
    }
    projected = {}
    for key, value in (packet or {}).items():
        if key in always_keep:
            projected[key] = copy.deepcopy(value)
            retained_leaf_count += 1
            continue
        selected = retain(value, [str(key)])
        if selected is not omitted:
            projected[key] = selected

    if not projected:
        raise ValueError("Cue-specific evidence projection produced an empty packet.")
    source_hash = hashlib.sha256(json.dumps(
        packet or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    projected_hash = hashlib.sha256(json.dumps(
        projected, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    audit = {
        "schema_version": "cue-scoped-packet-projection-v1",
        "source_packet_sha256": source_hash,
        "projected_packet_sha256": projected_hash,
        "cue_path_pattern_count": len(pattern_list),
        "cue_path_patterns": pattern_list,
        "retained_top_level_fields": sorted(projected),
        "omitted_top_level_fields": sorted(set(packet or {}) - set(projected)),
        "omitted_path_count": len(omitted_paths),
        "omitted_path_samples": omitted_paths[:60],
        "original_evidence_retained_in_audit": True,
        "projection_is_loss_aware": True,
    }
    return projected, audit


def evidence_atom_usage_report(batches: list[dict], questions: dict, cue_groups: dict, paths_for) -> dict:
    """Report which transmitted atoms are mapped to cue questions vs context-only."""
    cue_atom_counts = {}
    atom_rows = []
    batch_rows = []
    for batch in batches:
        batch_index = batch.get("batch_index")
        atoms = [atom for atom in (batch.get("atoms") or [])
                 if isinstance(atom, dict) and isinstance(atom.get("path"), list)]
        batch_cue_ids = set()
        batch_mapped = 0
        batch_context = 0
        for atom in atoms:
            path = atom["path"]
            matched = []
            for group, entries in questions.items():
                for item in entries:
                    cue_id = str(item.get("id") or "")
                    try:
                        full_paths, reduced_paths = paths_for(group, cue_id)
                        patterns = list(reduced_paths or full_paths)
                    except KeyError:
                        patterns = []
                    if group == "interactions":
                        patterns.extend([
                            "factor_evidence.interaction_functional_audit.outcome_classification",
                            "factor_evidence.interaction_functional_audit.viewports",
                        ])
                    if any(source_path_matches_pattern(path, pattern) for pattern in patterns):
                        matched.append(cue_id)
            matched = sorted(set(matched))
            batch_cue_ids.update(matched)
            if matched:
                batch_mapped += 1
                for cue_id in matched:
                    cue_atom_counts[cue_id] = cue_atom_counts.get(cue_id, 0) + 1
            else:
                batch_context += 1
            atom_rows.append({
                "batch_index": batch_index,
                "path": path,
                "cue_ids": matched,
                "classification": "cue_mapped" if matched else "context_only_or_unmapped",
            })
        batch_rows.append({
            "batch_index": batch_index,
            "atom_count": len(atoms),
            "cue_mapped_atom_count": batch_mapped,
            "context_only_or_unmapped_atom_count": batch_context,
            "scoped_cue_ids": sorted(batch_cue_ids),
        })
    total = sum(row["atom_count"] for row in batch_rows)
    mapped = sum(row["cue_mapped_atom_count"] for row in batch_rows)
    context = sum(row["context_only_or_unmapped_atom_count"] for row in batch_rows)
    return {
        "schema_version": "nim-evidence-atom-usage-v1",
        "batch_count": len(batch_rows),
        "transmitted_atom_count": total,
        "cue_mapped_atom_count": mapped,
        "context_only_or_unmapped_atom_count": context,
        "cue_mapped_atom_percent": round(100 * mapped / max(1, total), 2),
        "context_only_or_unmapped_atom_percent": round(100 * context / max(1, total), 2),
        "cue_atom_counts": dict(sorted(cue_atom_counts.items())),
        "batches": batch_rows,
        "atom_rows": atom_rows,
        "note": "Context-only/unmapped is not automatically waste: factor-level audit evidence may be required. Review these paths before removing them.",
    }
