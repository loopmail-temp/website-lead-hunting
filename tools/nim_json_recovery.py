"""Conservative JSON recovery for structured NIM responses."""
from __future__ import annotations

import json
import re
from typing import Callable


def _candidate_objects(text: str):
    decoder = json.JSONDecoder()
    starts = []
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                starts.append(index)
            depth += 1
        elif char == "}" and depth:
            depth -= 1
    for index in starts:
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value, text[index:end]


def extract_valid_json(text: str, predicate: Callable[[dict], bool]) -> dict | None:
    matches = []
    for value, _raw in _candidate_objects(text):
        try:
            if predicate(value):
                matches.append(value)
        except Exception:
            continue
    return matches[0] if len(matches) == 1 else None


def _recover_complete_members(text: str, predicate: Callable[[dict], bool]) -> dict | None:
    """Recover only fully decoded top-level key/value pairs before truncation."""
    candidate = text.lstrip("\ufeff").strip()
    if not candidate.startswith("{"):
        return None
    decoder = json.JSONDecoder()
    index = 1
    recovered = {}
    while True:
        while index < len(candidate) and candidate[index].isspace():
            index += 1
        if index >= len(candidate) or candidate[index] in "}]":
            break
        if candidate[index] == ",":
            index += 1
            continue
        try:
            key, end = decoder.raw_decode(candidate, index)
            if not isinstance(key, str):
                break
            index = end
            while index < len(candidate) and candidate[index].isspace():
                index += 1
            if index >= len(candidate) or candidate[index] != ":":
                break
            index += 1
            while index < len(candidate) and candidate[index].isspace():
                index += 1
            value, end = decoder.raw_decode(candidate, index)
        except json.JSONDecodeError:
            break
        if key in recovered:
            return None
        recovered[key] = value
        index = end
        while index < len(candidate) and candidate[index].isspace():
            index += 1
        if index < len(candidate) and candidate[index] == ",":
            index += 1
            continue
        if index < len(candidate) and candidate[index] == "}":
            # A fully closed object followed by other text is ambiguous, not truncation.
            return None
        if index >= len(candidate):
            break
        return None
    if not recovered:
        return None
    try:
        return recovered if predicate(recovered) else None
    except Exception:
        return None


def sanitize_json_response(text: str, predicate: Callable[[dict], bool]) -> dict:
    """Strip harmless wrappers and preserve complete data without inventing findings."""
    if not isinstance(text, str) or not text.strip():
        return {"status": "failed", "method": "empty_response", "text": ""}
    original = text
    candidate = text.lstrip("\ufeff").strip()
    fence = chr(96) * 3
    candidate = re.sub(r"^\s*" + re.escape(fence) + r"(?:json)?\s*", "", candidate, flags=re.I)
    candidate = re.sub(r"\s*" + re.escape(fence) + r"\s*$", "", candidate)

    candidates = list(_candidate_objects(candidate))
    direct = extract_valid_json(candidate, predicate)
    if direct is not None and len(candidates) == 1:
        raw_object = candidates[0][1]
        changed = candidate.strip() != raw_object.strip() or candidate != original.strip()
        return {
            "status": "recovered" if changed else "valid",
            "method": "wrapper_or_fence_removal" if changed else "none",
            "text": json.dumps(direct, ensure_ascii=False),
            "value": direct,
        }

    punctuation_fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
    value = extract_valid_json(punctuation_fixed, predicate)
    if value is not None and len(list(_candidate_objects(punctuation_fixed))) == 1:
        return {
            "status": "recovered",
            "method": "trailing_comma_removal",
            "text": json.dumps(value, ensure_ascii=False),
            "value": value,
        }

    partial = _recover_complete_members(candidate, predicate)
    if partial is not None:
        return {
            "status": "recovered",
            "method": "complete_members_before_truncation",
            "text": json.dumps(partial, ensure_ascii=False),
            "value": partial,
            "partial": True,
        }
    return {"status": "failed", "method": "requires_model_repair", "text": candidate}
