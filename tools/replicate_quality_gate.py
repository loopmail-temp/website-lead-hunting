"""Replicate aggregation and conditional quality retries for website assessments."""
from __future__ import annotations

import math

SEVERITY_ORDER = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}
SEVERITY_NAME = {value: key for key, value in SEVERITY_ORDER.items()}

# Scoring policy: core factors gate eligibility; optional factors never do.
REQUIRED_FACTORS = (
    "hero_imagery", "design_freshness", "readability", "layout_mobile", "broken_images",
)
OPTIONAL_FACTORS = ("image_quality", "interactions")


def _factor_map(replicate):
    return replicate.get("factors") or {}


def _complete_required_replicate(replicate):
    factors = _factor_map(replicate)
    return all(_valid(factors.get(name)) for name in REQUIRED_FACTORS)


def _select_complete_baseline(replicates, baseline_count):
    """Use the first N fully valid attempts; a complete retry may replace a failed slot."""
    attempts = list(replicates)
    original = attempts[:baseline_count]
    complete = [item for item in attempts if _complete_required_replicate(item)]
    if len(complete) >= baseline_count:
        selected = complete[:baseline_count]
        replaced = [item.get("replicate") for item in original if item not in selected]
        return selected, replaced, True
    return original, [], False



def select_scoring_replicates(replicates, selected_replicate_ids, required_count=3):
    """Return only the quality gate's selected whole-replicate scoring set."""
    selected_ids = list(selected_replicate_ids or [])
    if len(selected_ids) != int(required_count) or len(set(selected_ids)) != int(required_count):
        raise ValueError("Quality gate must select exactly " + str(required_count) + " unique scoring replicates.")
    by_id = {}
    for item in replicates:
        replicate_id = item.get("replicate")
        if replicate_id in by_id:
            raise ValueError("Duplicate replicate ID in assessment attempts: " + str(replicate_id))
        by_id[replicate_id] = item
    missing = [replicate_id for replicate_id in selected_ids if replicate_id not in by_id]
    if missing:
        raise ValueError("Selected scoring replicate(s) are missing from attempts: " + str(missing))
    return [by_id[replicate_id] for replicate_id in selected_ids]

def _valid(factor):
    if not isinstance(factor, dict):
        return False
    if factor.get("state") == "not_applicable":
        return True
    return factor.get("state") == "assessed" and str(factor.get("severity") or "").casefold() in SEVERITY_ORDER


def build_replicate_quality_gate(replicates, baseline_count=3, retry_attempted=False,
                                retry_evidence_available=None,
                                maximum_additional_replicates=None):
    """Queue whole-replicate replacements until the baseline is complete or capped."""
    attempts = list(replicates)
    retry_evidence_available = retry_evidence_available or {}
    maximum_additional_replicates = (
        baseline_count if maximum_additional_replicates is None
        else max(0, int(maximum_additional_replicates))
    )
    baseline, replaced_replicates, replacement_used = _select_complete_baseline(attempts, baseline_count)
    original = attempts[:baseline_count]
    retry_items = attempts[baseline_count:]
    retries_used = len(retry_items)
    complete_retry_items = [item for item in retry_items if _complete_required_replicate(item)]
    whole_baseline_complete = (
        len(baseline) >= baseline_count
        and all(_complete_required_replicate(item) for item in baseline)
    )
    names = sorted({name for item in original for name in _factor_map(item)}
                   | set(REQUIRED_FACTORS) | set(OPTIONAL_FACTORS))
    diagnostics = {}
    retry_focus = []
    for name in names:
        entries = [(item.get("replicate"), _factor_map(item).get(name)) for item in original]
        valid = [(rid, factor) for rid, factor in entries if _valid(factor)]
        missing = len(entries) - len(valid)
        values = [SEVERITY_ORDER[str(factor.get("severity")).casefold()]
                  for _, factor in valid if factor.get("state") == "assessed"]
        spread = max(values) - min(values) if len(values) >= 2 else 0
        evidence_available = bool(retry_evidence_available.get(name))
        retry_valid_items = [item for item in complete_retry_items
                             if _valid(_factor_map(item).get(name))]
        retry_values = [SEVERITY_ORDER[str((_factor_map(item).get(name) or {}).get("severity")).casefold()]
                        for item in retry_valid_items
                        if (_factor_map(item).get(name) or {}).get("state") == "assessed"]
        final_values = values + retry_values
        final_valid_count = min(baseline_count, len(valid) + len(retry_valid_items))
        final_spread = max(final_values) - min(final_values) if len(final_values) >= 2 else 0
        reasons = []
        if missing and evidence_available and not whole_baseline_complete and name in REQUIRED_FACTORS:
            reasons.append("required_factor_missing_with_supporting_capture_evidence")
            if retries_used < maximum_additional_replicates:
                retry_focus.append(name)
        if missing and retries_used and final_valid_count >= baseline_count:
            status = "retry_completed_variation_persists" if final_spread > 1 else "retry_resolved"
        elif missing and evidence_available and retries_used < maximum_additional_replicates and not whole_baseline_complete:
            status = "retry_queued"
        elif missing and retries_used >= maximum_additional_replicates and maximum_additional_replicates:
            status = "retry_limit_reached"
        elif missing >= 2:
            status = "systematic_evidence_gap"
        elif missing:
            status = "insufficient_replicate_evidence"
        elif spread:
            status = "normal_variation"
        else:
            status = "consistent"
        diagnostics[name] = {
            "status": status,
            "baseline_replicates": len(entries),
            "valid_replicates": len(valid),
            "missing_replicates": missing,
            "severity_values": [factor.get("severity") for _, factor in valid],
            "severity_spread_levels": spread,
            "complete_retry_replicate_ids": [item.get("replicate") for item in retry_valid_items],
            "final_valid_replicates": final_valid_count,
            "final_severity_spread_levels": final_spread,
            "retry_reasons": reasons,
            "retry_attempted": bool(retries_used),
        }
    return {
        "version": "replicate-quality-gate-v2",
        "baseline_replicates": len(baseline),
        "selected_baseline_replicate_ids": [item.get("replicate") for item in baseline],
        "replaced_incomplete_replicate_ids": replaced_replicates,
        "replacement_replicate_ids": [item.get("replicate") for item in baseline if item.get("replicate") not in [r.get("replicate") for r in attempts[:baseline_count]]],
        "replacement_used": replacement_used,
        "maximum_additional_replicates": maximum_additional_replicates,
        "additional_replicates_used": retries_used,
        "retry_attempted": bool(retry_attempted or retries_used),
        "retry_focus_factors": sorted(retry_focus),
        "retry_queued": bool(retry_focus and retries_used < maximum_additional_replicates),
        "retry_evidence_available_factors": sorted(
            name for name, available in retry_evidence_available.items() if available
        ),
        "factor_diagnostics": diagnostics,
        "policy": {
            "normal_variation": "A severity spread of zero or one ordered level is accepted without retry.",
            "retry_trigger": "Queue a whole independent replicate when any required baseline factor is missing and the capture contains supporting evidence; continue until the requested number of complete replicates is selected or the retry cap is reached.",
            "no_retry_for_variation": "Severity spread alone never triggers a retry; do not repeat the same evidence packet merely to average disagreement.",
            "systematic_gap": "A gap is unresolved after the bounded retry budget is exhausted or supporting capture evidence is unavailable.",
            "retry_limit": "At most maximum_additional_replicates additional whole-replicate attempts; default is the requested baseline count.",
            "score_gate": "Scoring requires the requested number of complete independently eligible replicates. Each complete retry can replace one incomplete baseline; incomplete retries remain audit-only.",
        },
    }


def aggregate_factor_replicates(replicates, baseline_count=3, retry_focus_factors=None):
    """Average only selected complete replicates; retries never add partial factor means."""
    baseline, replaced_replicates, replacement_used = _select_complete_baseline(replicates, baseline_count)
    names = sorted({name for item in replicates for name in _factor_map(item)})
    factors = {}
    means = {}
    for name in names:
        selected = list(baseline)
        observations = [(item.get("replicate"), _factor_map(item).get(name)) for item in selected]
        valid = [(rid, factor) for rid, factor in observations if _valid(factor)]
        assessed = [(rid, factor) for rid, factor in valid if factor.get("state") == "assessed"]
        na = [(rid, factor) for rid, factor in valid if factor.get("state") == "not_applicable"]
        values = [SEVERITY_ORDER[str(factor.get("severity")).casefold()] for _, factor in assessed]
        if len(assessed) >= baseline_count:
            mean_value = sum(values) / len(values)
            # Half values round up (toward greater severity).
            aggregate_index = int(math.floor(mean_value + 0.5))
            aggregate_severity = SEVERITY_NAME[aggregate_index]
            evidence_parts = []
            for rid, factor in assessed:
                note = str(factor.get("evidence") or "").strip()
                if note and note not in evidence_parts:
                    evidence_parts.append("R" + str(rid) + ": " + note)
            factors[name] = {
                "state": "assessed",
                "severity": aggregate_severity,
                "source": "replicate_mean",
                "evidence": "Factor severity mean across " + str(len(assessed)) + " valid replicates (ordered severity index mean " +
                    str(round(mean_value, 3)) + "; range " + str(min(values)) + "–" + str(max(values)) +
                    "). " + " | ".join(evidence_parts)[:5000],
                "replicate_aggregation": {
                    "valid_replicates": [rid for rid, _ in assessed],
                    "required_valid_replicates": baseline_count,
                    "replicate_evidence_gates": [
                        {
                            "replicate": rid,
                            "status": (factor.get("evidence_gate") or {}).get("status"),
                            "basis": (factor.get("evidence_gate") or {}).get("basis"),
                            "supporting_cue_ids": list((factor.get("evidence_gate") or {}).get("supporting_cue_ids") or []),
                            "evidence_confidence": factor.get("evidence_confidence"),
                        }
                        for rid, factor in assessed
                    ],
                    "severity_values": [factor.get("severity") for _, factor in assessed],
                    "severity_index_mean": round(mean_value, 3),
                    "severity_index_range": [min(values), max(values)],
                    "aggregate_severity": aggregate_severity,
                    "rounding": "ties round toward greater severity",
                },
            }
            means[name] = factors[name]["replicate_aggregation"]
        elif len(na) >= baseline_count and not assessed:
            factors[name] = {
                "state": "not_applicable", "severity": None, "source": "replicate_consensus",
                "evidence": "All required baseline replicates independently confirmed this factor is not applicable.",
            }
            means[name] = {"valid_replicates": [rid for rid, _ in na], "not_applicable": True}
        else:
            factors[name] = {
                "state": "uncertain", "severity": None, "source": "replicate_quality_gate",
                "evidence": "Insufficient valid replicate evidence: " + str(len(assessed)) + "/" +
                    str(baseline_count) + " required factor observations. Missing or uncertain evidence was not treated as clean.",
                "replicate_aggregation": {
                    "valid_replicates": [rid for rid, _ in assessed],
                    "required_valid_replicates": baseline_count,
                    "missing_replicates": [rid for rid, factor in observations if not _valid(factor)],
                },
            }
            means[name] = factors[name]["replicate_aggregation"]
    # Merge cue-level support so downstream evidence gates can validate the
    # averaged factor findings. A cue is retained only when a strict majority agrees.
    cue_answers = {}
    cue_evidence = {}
    cue_names = sorted({cue for item in replicates for cue in (item.get("cue_answers") or {})})
    for cue in cue_names:
        observations = [(item.get("cue_answers") or {}).get(cue) for item in baseline]
        observations = [str(value).strip().casefold() for value in observations if value is not None]
        if not observations:
            continue
        counts = {value: observations.count(value) for value in set(observations)}
        winner = max(counts, key=counts.get)
        if counts[winner] * 2 <= len(observations):
            winner = "not_visible"
        cue_answers[cue] = winner
        notes = []
        for item in baseline:
            if (item.get("cue_answers") or {}).get(cue) == winner:
                note = str((item.get("cue_evidence") or {}).get(cue) or "").strip()
                if note and note not in notes:
                    notes.append(note)
        if notes:
            cue_evidence[cue] = " | ".join(notes)[:4000]
    baseline_coverage = []
    for item in baseline:
        factor_map = _factor_map(item)
        missing_required = [
            name for name in REQUIRED_FACTORS
            if not _valid(factor_map.get(name))
        ]
        baseline_coverage.append({
            "replicate": item.get("replicate"),
            "complete": not missing_required,
            "missing_required_factors": missing_required,
        })
    complete_ids = [item["replicate"] for item in baseline_coverage if item["complete"]]
    original_ids = [item.get("replicate") for item in list(replicates[:baseline_count])]
    replacement_ids = [item.get("replicate") for item in baseline if item.get("replicate") not in original_ids]
    return {
        "replicate": "aggregate",
        "replicate_coverage": {
            "required_factor_count": len(REQUIRED_FACTORS),
            "baseline_replicate_count": len(baseline),
            "complete_baseline_replicate_count": len(complete_ids),
            "original_baseline_replicate_ids": original_ids,
            "selected_baseline_replicate_ids": [item.get("replicate") for item in baseline],
            "replaced_incomplete_replicate_ids": [rid for rid in original_ids if rid not in [item.get("replicate") for item in baseline]],
            "replacement_replicate_ids": replacement_ids,
            "retry_replicates_used_as_whole_replacements": replacement_ids,
            "required_complete_baseline_replicates": baseline_count,
            "complete_replicate_ids": complete_ids,
            "replicates": baseline_coverage,
            "scoring_eligible": len(complete_ids) >= baseline_count,
            "policy": "Each selected baseline replicate independently contains all five required factors. A fully valid additional replicate replaces an incomplete original attempt; incomplete retries remain audit-only and cannot contribute factor-wise fragments."
        },
        "factors": factors,
        "factor_severities": {name: factor.get("severity") for name, factor in factors.items()},
        "factor_means": means,
        "cue_answers": cue_answers,
        "cue_evidence": cue_evidence,
        "design_freshness_justification": " | ".join(
            str(item.get("design_freshness_justification") or "").strip()
            for item in baseline if str(item.get("design_freshness_justification") or "").strip()
        )[:4000],
        "replicates_included": [item.get("replicate") for item in baseline],
        "retry_replicates_included_for": [],
        "evidence_mode": "ocr_dom_cv_text_only",
        "image_payloads_sent_to_nim": False,
    }

def finalize_replicate_quality_gate(quality_gate, aggregate_record):
    """Attach core-factor completeness and separate optional-factor coverage."""
    factors = aggregate_record.get("factors") or {}
    required_unresolved = sorted(
        name for name in REQUIRED_FACTORS
        if (factors.get(name) or {}).get("state") not in {"assessed", "not_applicable"}
    )
    optional_assessed = sorted(
        name for name in OPTIONAL_FACTORS
        if (factors.get(name) or {}).get("state") == "assessed"
    )
    optional_not_applicable = sorted(
        name for name in OPTIONAL_FACTORS
        if (factors.get(name) or {}).get("state") == "not_applicable"
    )
    optional_unassessed = sorted(
        name for name in OPTIONAL_FACTORS
        if (factors.get(name) or {}).get("state") not in {"assessed", "not_applicable"}
    )
    statuses = [item.get("status") for item in
                (quality_gate.get("factor_diagnostics") or {}).values()]
    persistent = any(status in {
        "systematic_evidence_gap", "retry_did_not_resolve_gap",
        "retry_completed_variation_persists", "retry_limit_reached",
    } for status in statuses)
    replicate_coverage = aggregate_record.get("replicate_coverage") or {}
    complete_replicates = int(replicate_coverage.get("complete_baseline_replicate_count") or 0)
    required_replicates = int(replicate_coverage.get("required_complete_baseline_replicates") or
                              quality_gate.get("baseline_replicates") or 3)
    whole_replicate_complete = bool(replicate_coverage.get("scoring_eligible"))
    if required_unresolved or persistent or not whole_replicate_complete:
        level = "low"
    elif any(status in {"normal_variation", "retry_resolved"} for status in statuses):
        level = "medium"
    else:
        level = "high"
    quality_gate["evidence_completeness"] = {
        "status": "incomplete" if required_unresolved else "complete",
        "required_factor_count": len(REQUIRED_FACTORS),
        "assessed_required_factors": [
            name for name in REQUIRED_FACTORS
            if (factors.get(name) or {}).get("state") in {"assessed", "not_applicable"}
        ],
        "unresolved_factors": required_unresolved,
        "optional_factor_count": len(OPTIONAL_FACTORS),
        "optional_assessed_factors": optional_assessed,
        "optional_unassessed_factors": optional_unassessed,
        "optional_not_applicable_factors": optional_not_applicable,
        "whole_replicate_completeness": {
            "status": "complete" if whole_replicate_complete else "incomplete",
            "complete_baseline_replicate_count": complete_replicates,
            "required_complete_baseline_replicates": required_replicates,
            "complete_replicate_ids": replicate_coverage.get("complete_replicate_ids", []),
            "selected_baseline_replicate_ids": replicate_coverage.get("selected_baseline_replicate_ids", []),
            "replaced_incomplete_replicate_ids": replicate_coverage.get("replaced_incomplete_replicate_ids", []),
            "replacement_replicate_ids": replicate_coverage.get("replacement_replicate_ids", []),
            "replicates": replicate_coverage.get("replicates", []),
            "conditional_retry_counts_as_baseline": bool(replicate_coverage.get("replacement_replicate_ids")),
        },
        "scoring_eligible": not required_unresolved and whole_replicate_complete,
    }
    quality_gate["confidence"] = {
        "level": level,
        "meaning": "Descriptive repeatability/evidence confidence, not a calibrated probability.",
        "persistent_variation": persistent,
        "normal_variation_accepted": any(status == "normal_variation" for status in statuses),
    }
    return quality_gate
