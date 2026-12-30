"""Merged v9 + structural-audit cue registry.

Every ID has a prompt question, factor, and explicit evidence path. Structural
checks that are not in v9 receive a conservative text-only question and remain
marked as supplemental so they cannot be mistaken for v9 parity questions.
"""
from __future__ import annotations

from nim_visual_cue_calibration_v9 import CUE_QUESTIONS as V9_CUE_QUESTIONS
from evidence_cue_sufficiency_audit import CUE_GROUPS as AUDIT_CUE_GROUPS, paths_for as audit_paths_for

FACTOR_BY_GROUP = {
    "design_freshness_desktop": "design_freshness",
    "design_freshness_mobile": "design_freshness",
    "design_freshness_modern_evidence": "design_freshness",
    "screenshot_freshness": "design_freshness",
    "readability": "readability",
    "layout_mobile": "layout_mobile",
    "hero_imagery": "hero_imagery",
    "page_flow": "layout_mobile",
    "image_quality": "image_quality",
    "broken_images": "broken_images",
    "interactions": "interactions",
}

def _fallback_paths(group: str, cue_id: str) -> list[str]:
    if group == "interactions":
        return ["factor_evidence.interaction_functional_audit.outcome_classification",
                "factor_evidence.interaction_functional_audit.viewports"]
    viewport = "mobile" if cue_id.endswith("_mobile") else "desktop"
    view_prefix = "views.mobile_" if viewport == "mobile" else "views.desktop_"
    return [
        view_prefix + "top.ocr_text",
        view_prefix + "mid.ocr_text",
        view_prefix + "lower.ocr_text",
        view_prefix + "bottom.ocr_text",
        f"browser_dom_ground_truth.{viewport}.headings",
        f"browser_dom_ground_truth.{viewport}.sections",
    ]

def _question_for(cue_id: str) -> str:
    label = cue_id.replace("_", " ")
    return ("Does the supplied text-only evidence establish this assessment condition: "
            + label + "? If the mapped evidence does not directly establish it, return "
            "not_visible/inconclusive rather than infer a defect.")

AGGREGATE_CUE_IDS = {
    "overall_visual_age_desktop", "overall_visual_age_mobile",
    "multiple_areas_dated_desktop", "multiple_areas_dated_mobile",
    "modern_hierarchy_coherent", "modern_typography_coherent",
    "modern_component_system_consistent", "modern_layout_responsive",
    "modern_color_system_coherent", "modern_presentation_coherent",
}

CUE_QUESTIONS: dict[str, list[tuple[str, str]]] = {}
CUE_METADATA: dict[str, dict] = {}

for group, entries in V9_CUE_QUESTIONS.items():
    factor = FACTOR_BY_GROUP.get(group, group)
    for cue_id, question in entries:
        try:
            full_paths, reduced_paths = audit_paths_for(group, cue_id)
            paths = list(reduced_paths or full_paths)
        except KeyError:
            paths = _fallback_paths(group, cue_id)
        CUE_QUESTIONS.setdefault(group, []).append((cue_id, question))
        CUE_METADATA[cue_id] = {
            "factor": factor, "group": group, "question": question,
            "evidence_paths": paths, "registry_source": "v9",
            "cue_kind": "question",
        }

for group, (factor, cue_ids) in AUDIT_CUE_GROUPS.items():
    for cue_id in cue_ids:
        if cue_id in CUE_METADATA:
            continue
        question = _question_for(cue_id)
        try:
            full_paths, reduced_paths = audit_paths_for(group, cue_id)
            paths = list(reduced_paths or full_paths)
        except KeyError:
            paths = _fallback_paths(group, cue_id)
        CUE_QUESTIONS.setdefault(group, []).append((cue_id, question))
        CUE_METADATA[cue_id] = {
            "factor": factor, "group": group, "question": question,
            "evidence_paths": paths, "registry_source": "structural_audit",
            "cue_kind": ("aggregate_check" if cue_id in AGGREGATE_CUE_IDS else "supplemental_question"),
        }

ALL_CUE_IDS = tuple(sorted(CUE_METADATA))
if len(ALL_CUE_IDS) != 74:
    raise RuntimeError(f"Merged cue registry must contain 74 unique IDs; got {len(ALL_CUE_IDS)}")
if any(not item["question"] or not item["factor"] or not item["evidence_paths"]
       for item in CUE_METADATA.values()):
    raise RuntimeError("Every merged cue must have a question, factor, and evidence mapping.")

CUE_GROUPS = {
    group: (
        FACTOR_BY_GROUP.get(group, group),
        [cue_id for cue_id, _question in entries],
    )
    for group, entries in CUE_QUESTIONS.items()
}

def paths_for(group: str, cue_id: str):
    item = CUE_METADATA.get(cue_id)
    if item is None or item["group"] != group:
        raise KeyError((group, cue_id))
    paths = list(item["evidence_paths"])
    return paths, paths
