"""Consistency checks for model-written design evidence summaries."""
import re


def guard_unmeasured_mobile_scaling_claims(value, scaled_mobile_layout):
    """Remove narrative claims of desktop-width mobile scaling unless geometry measured it."""
    if scaled_mobile_layout or not isinstance(value, str) or not value.strip():
        return value, 0
    parts = re.split(r"(?<=[.!?])\s+|;\s+", value)
    kept = []
    removed = 0
    scaling = re.compile(r"\b(?:scaled?\s+down|scaling|scale[sd]?\s+to\s+fit|reduced\s+to\s+fit)\b", re.I)
    desktop_width = re.compile(r"\b(?:fixed[\s-]?width|desktop[\s-]?width|desktop\s+layout|canvas)\b", re.I)
    for part in parts:
        if scaling.search(part) and desktop_width.search(part):
            removed += 1
            continue
        kept.append(part)
    if removed:
        kept.append("Mobile desktop-width scaling is not established by the current capture (desktop_width_scaled_to_mobile=false).")
    return "; ".join(part for part in kept if part), removed


def append_missing_dated_visual_evidence(existing, normalized_note):
    """Append hash-bound local evidence when any required dated-cue tag is absent."""
    existing = str(existing or "").strip()
    normalized_note = str(normalized_note or "").strip()
    required_tags = (r"\bArea\s*:", r"\bMeasurement\s*:", r"\bDated\s+visual\s+indicator\s*:")
    if all(re.search(tag, existing, re.I) for tag in required_tags):
        return existing, False
    if not normalized_note:
        return existing, False
    return (existing + " " + normalized_note).strip()[:1800], True
