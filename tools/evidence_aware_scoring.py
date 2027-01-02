"""Evidence-aware gates for OCR/DOM/CV diagnostic scoring.

Five core factors are required for a score. Image quality and interactions are
optional: score them only when supported, otherwise report them as unassessed
and exclude them without penalty. The fixed v25 point maps and thresholds
remain authoritative.
"""
from __future__ import annotations

import re

from readability_severity import READABILITY_CUES, classify_readability_severity

REQUIRED_FACTORS = (
    "hero_imagery", "design_freshness", "readability", "layout_mobile",
    "broken_images",
)
OPTIONAL_FACTORS = ("image_quality", "interactions")
VALID_SEVERITIES = {"none", "minor", "moderate", "severe"}

def _uncertain(factor: dict, reason: str, detail: str) -> None:
    # Preserve the proposed severity as a candidate: uncertainty is about
    # evidence confidence, not proof of zero datedness or contemporary design.
    if factor.get("severity") in VALID_SEVERITIES:
        factor["candidate_severity"] = factor["severity"]
    factor["state"] = "uncertain"
    factor["severity"] = None
    factor["evidence_confidence"] = "unresolved"
    factor["evidence_gate"] = {"status": "blocked", "reason": reason, "detail": detail}


DESIGN_DIMENSION_PROPERTIES = {
 "visual_hierarchy_composition":("heading","body","ratio","position","box","gap","spacing"),
 "typography":("font","line_height","line-height","weight","letter","text_transform","font_size","uppercase"),
 "component_consistency":("control","style","signature","border","radius","padding","shadow","card","button"),
 "layout_conventions":("viewport","width","overflow","scale","breakpoint","grid","flex","layout"),
 "color_visual_consistency":("color","contrast","background","foreground","palette","border_color"),
 "contemporary_presentation_patterns":("section","presentation","image","background","hero","gallery","surface")}
MODERN_DESIGN_CUE_DIMENSIONS = {
 "modern_hierarchy_coherent":"visual_hierarchy_composition","modern_typography_coherent":"typography",
 "modern_component_system_consistent":"component_consistency","modern_layout_responsive":"layout_conventions",
 "modern_color_system_coherent":"color_visual_consistency","modern_presentation_coherent":"contemporary_presentation_patterns"}
def _design_cue_dimension(cue_id):
 if cue_id in MODERN_DESIGN_CUE_DIMENSIONS:return MODERN_DESIGN_CUE_DIMENSIONS[cue_id]
 cue=cue_id.casefold()
 if cue.startswith("dated_graphics_"):return "component_consistency"
 if any(x in cue for x in ("typography","branding","font")):return "typography"
 if any(x in cue for x in ("navigation","control","component")):return "component_consistency"
 if any(x in cue for x in ("layout","responsive","overflow")):return "layout_conventions"
 if any(x in cue for x in ("color","surface")):return "color_visual_consistency"
 if any(x in cue for x in ("section","presentation","background","hero")):return "contemporary_presentation_patterns"
 if any(x in cue for x in ("hierarchy","composition")):return "visual_hierarchy_composition"
 if "visual_inconsistency" in cue:return "component_consistency"
 return None
# Neutral consistency, typography, palette, and spacing measurements do not
# establish that a design is contemporary. These allowlisted patterns are
# deliberately specific and must be named in the evidence note for the
# corresponding measured dimension.
MODERN_DESIGN_INDICATORS = {
 "visual_hierarchy_composition": ("asymmetric editorial grid", "fluid typographic scale using clamp", "responsive type scale using clamp"),
 "typography": ("variable font", "variable font axes", "fluid typography using clamp"),
 "component_consistency": ("token-driven component variants", "shared design tokens with interactive states", "design-token-driven component system"),
 "layout_conventions": ("container queries", "container-query-driven reflow", "fluid grid with breakpoint-specific reflow"),
 "color_visual_consistency": ("oklch", "oklab", "color-mix(", "wide-gamut color"),
 "contemporary_presentation_patterns": ("art-directed responsive imagery", "layered full-bleed editorial composition", "scroll-driven animation", "responsive editorial grid"),
}
DATED_DESIGN_INDICATORS = {
 "typography": ("decorative display font used for body", "inconsistent typographic hierarchy", "body text below 12px", "unreadably condensed body typography", "multiple conflicting font systems within the same role"),
 "component_consistency": ("skeuomorphic", "beveled", "embossed", "glossy raised controls", "ornamental illustrated logo", "ornamental clip-art logo", "image-sliced navigation", "sprite-based navigation controls", "image-based dropdown arrows"),
 "layout_conventions": ("table-based page layout", "fixed-width canvas without mobile reflow", "desktop-width layout scaled down on mobile"),
 "color_visual_consistency": ("repeating bitmap texture", "tiled background texture", "skeuomorphic color-and-surface treatment", "beveled gradient surface system"),
 "contemporary_presentation_patterns": ("skeuomorphic presentation", "beveled panel framing", "repeating bitmap texture", "image-sliced gallery framing", "fixed-width canvas without mobile reflow", "bootstrap 3 grid with repeated three-column panels", "legacy bootstrap 3 grid with repeated three-column panels", "legacy bootstrap 3 multi-column grid with rigid multi-column layout"),
}

def _modern_visual_indicator(cue, dimension, note):
 """Require an explicit contemporary pattern; consistency metrics alone are neutral."""
 norm = str(note or "").casefold()
 return any(indicator in norm for indicator in MODERN_DESIGN_INDICATORS.get(dimension, ()))

def _dated_visual_indicator(cue, dimension, note):
 """Require a specific dated visual convention, not a neutral measurement."""
 norm = str(note or "").casefold()
 return any(indicator in norm for indicator in DATED_DESIGN_INDICATORS.get(dimension, ()))


DATED_INDICATOR_FAMILIES = {
    "skeuomorphic_surface": ("skeuomorphic", "beveled", "embossed", "glossy raised controls", "skeuomorphic color-and-surface treatment", "beveled gradient surface system", "beveled panel framing", "skeuomorphic presentation"),
    "ornamental_illustrated_branding": ("ornamental illustrated logo", "ornamental clip-art logo"),
    "legacy_image_navigation": ("image-sliced navigation", "sprite-based navigation controls", "sprite-based dropdown arrows", "image-based dropdown arrows"),
    "rigid_nonresponsive_layout": ("table-based page layout", "fixed-width canvas without mobile reflow", "desktop-width layout scaled down on mobile"),
    "legacy_typography": ("decorative display font used for body", "unreadably condensed body typography", "body text below 12px"),
    "bitmap_texture": ("repeating bitmap texture", "tiled background texture", "image-sliced gallery framing"),
    # Version-specific legacy grid plus a measured repeated-panel treatment is
    # a dated presentation convention; merely detecting Bootstrap or a grid is not.
    "legacy_framework_grid": (
        "bootstrap 3 grid with repeated three-column panels",
        "legacy bootstrap 3 grid with repeated three-column panels",
        "legacy bootstrap 3 multi-column grid with rigid multi-column layout",
    ),
}
WEAK_DATED_CORROBORATORS = {
    "typography": ("all-caps branding", "uppercase branding", "mixed heading/body font families", "inconsistent heading/body font families"),
    "component_consistency": ("repeated image-overlay service cards", "repeated image-overlay cards", "generic image-based menu icon", "deeply nested navigation"),
    "contemporary_presentation_patterns": ("repeated image-overlay service blocks", "repeated image-overlay service cards", "repeated service-card imagery", "repeated image-and-text cards"),
    "color_visual_consistency": ("earth-tone palette", "low contrast", "limited color palette", "red navigation links"),
}
def _dated_indicator_families(note):
    norm = str(note or "").casefold()
    return sorted(family for family, indicators in DATED_INDICATOR_FAMILIES.items()
                  if any(indicator in norm for indicator in indicators))

def _weak_dated_corroborators(note, dimension):
    norm = str(note or "").casefold()
    return [indicator for indicator in WEAK_DATED_CORROBORATORS.get(dimension, ())
            if indicator in norm]

def _design_evidence_validation(cue_answers, cue_evidence, derived_signals):
    """Validate modern and dated evidence separately; family diversity strengthens confidence only."""
    aliases = {
        "header_navigation": ("header", "navigation", "desktop_top", "mobile_top", "masthead", "brand", "logo", "desktop controls", "mobile controls"),
        "hero": ("hero", "banner"),
        "main_content": ("main content", "desktop content", "mobile content", "desktop sections", "mobile sections",
                         "desktop section", "mobile section", "desktop_mid", "mobile_mid", "desktop_lower", "mobile_lower", "services", "service cards", "about"),
        "gallery_portfolio": ("gallery", "portfolio", "project gallery"),
        "footer_contact": ("footer", "contact", "desktop_bottom", "mobile_bottom"),
    }
    dims = (derived_signals.get("design_freshness_evidence") or {}).get("dimensions") or {}
    covered = sum(1 for value in dims.values() if value.get("status") == "evidence_available")
    supported = {"modern": [], "dated": []}
    sd = {"modern": set(), "dated": set()}
    areas = {"modern": set(), "dated": set()}
    rejected, dated_roots, weak_roots = [], {}, {}
    for cue, answer in cue_answers.items():
        if str(answer).strip().casefold() != "yes":
            continue
        dimension = _design_cue_dimension(cue)
        if not dimension:
            continue
        side = "modern" if cue in MODERN_DESIGN_CUE_DIMENSIONS else "dated"
        note = str(cue_evidence.get(cue) or "")
        found = set()
        area_labels = [match.group(1).strip() for match in
                       re.finditer(r"\bAreas?\s*:\s*([^;\n]+)", note, re.I)]
        for label_text in area_labels:
            label = label_text.casefold()
            for area, names in aliases.items():
                if any(name in label for name in names):
                    found.add(area)
        # Only explicit Area/Areas tags establish page-region provenance.
        # Do not infer an area from incidental words elsewhere in the explanation.
        tagged = bool(re.search(r"\bMeasurement\s*:", note, re.I))
        dim = dims.get(dimension) or {}
        observations = [item for item in dim.get("observations") or []
                        if isinstance(item.get("measurements"), dict) and item["measurements"]]
        tokens = DESIGN_DIMENSION_PROPERTIES[dimension]
        relevant = [item for item in observations
                    if any(token in " ".join(str(key).casefold() for key in item["measurements"]) for token in tokens)]
        strong = _dated_indicator_families(note) if side == "dated" else []
        weak = _weak_dated_corroborators(note, dimension) if side == "dated" else []
        # An illustrated-logo claim is eligible only when the exact captured
        # crop has a hash-matched local visual review. A generic caption such
        # as "an image of an orchard logo" is not proof of ornamental styling.
        if "ornamental_illustrated_branding" in strong:
            review_matched = any(
                item.get("measurements", {}).get("local_visual_review_sha256_matched") is True
                for item in observations
            )
            if not review_matched:
                strong = [family for family in strong if family != "ornamental_illustrated_branding"]
        indicator_ok = (_modern_visual_indicator(cue, dimension, note) if side == "modern" else bool(strong or weak))
        failed_requirements = []
        if not area_labels:
            failed_requirements.append("missing_area_tag")
        elif not found:
            failed_requirements.append("unrecognized_named_area")
        if not tagged:
            failed_requirements.append("missing_measurement_tag")
        if dim.get("status") != "evidence_available" or not relevant:
            failed_requirements.append("missing_dimension_specific_measurement")
        if not indicator_ok:
            failed_requirements.append(
                "missing_modern_visual_indicator" if side == "modern"
                else "missing_dated_visual_indicator")
        if not failed_requirements:
            sd[side].add(dimension)
            areas[side].update(found)
            if side == "modern":
                supported[side].append(cue)
            else:
                supported[side].append(cue)
                for family in strong:
                    root = (family, sorted(found)[0])
                    dated_roots.setdefault(root, {"family": family, "area": root[1], "cue_id": cue})
                for indicator in weak:
                    root = (dimension, sorted(found)[0], indicator)
                    weak_roots.setdefault(root, {"dimension": dimension, "area": root[1],
                                                 "indicator": indicator, "cue_id": cue})
        else:
            if side == "dated" and weak and not strong:
                failed_requirements = [
                    "weak_dated_indicator_cannot_establish_datedness"
                    if item == "missing_dated_visual_indicator" else item
                    for item in failed_requirements
                ]
            rejected.append({
                "cue_id": cue, "side": side, "dimension": dimension,
                "reason": failed_requirements[0],
                "failed_requirements": failed_requirements,
                "area_labels": area_labels,
                "recognized_areas": sorted(found),
                "dimension_measurement_keys": sorted({
                    str(key) for item in relevant for key in item.get("measurements", {})
                }),
            })
    strong_count, weak_count = len(dated_roots), len(weak_roots)
    dated_sufficient = strong_count >= 1 and covered >= 4
    modern_sufficient = (len(supported["modern"]) >= 3 and len(sd["modern"]) >= 3
                         and len(areas["modern"]) >= 2 and covered >= 4)
    confidence = ("high" if strong_count >= 2 or (strong_count >= 1 and weak_count >= 2)
                  else "medium" if strong_count == 1 else "low" if weak_count else "none")
    families = sorted({item["family"] for item in dated_roots.values()})
    return {
        "modern_status": "sufficient" if modern_sufficient else "insufficient",
        "dated_status": "sufficient" if dated_sufficient else "insufficient",
        "modern_supporting_cue_ids": supported["modern"], "dated_supporting_cue_ids": supported["dated"],
        "modern_supporting_dimensions": sorted(sd["modern"]), "dated_supporting_dimensions": sorted(sd["dated"]),
        "modern_named_areas": sorted(areas["modern"]), "dated_named_areas": sorted(areas["dated"]),
        "dated_indicator_families": families, "dated_indicator_family_count": len(families),
        "dated_evidence_roots": list(dated_roots.values()), "dated_evidence_root_count": strong_count,
        "weak_dated_corroborators": list(weak_roots.values()), "weak_dated_corroborator_count": weak_count,
        "dated_evidence_confidence": confidence, "dimensions_with_evidence": covered, "rejected_cues": rejected,
    }

def _design_narrative_consistency(cue_answers, justification):
    """Detect direct disagreement between structured design-age cues and the written rationale."""
    dated_ids = (
        "overall_visual_age_desktop", "overall_visual_age_mobile",
        "multiple_areas_dated_desktop", "multiple_areas_dated_mobile",
    )
    dated_yes = [key for key, value in cue_answers.items()
                 if (key.startswith(("legacy_", "dated_graphics_")) or key in dated_ids)
                 and str(value).strip().casefold() == "yes"]
    dated_no = [key for key, value in cue_answers.items()
                if (key.startswith(("legacy_", "dated_graphics_")) or key in dated_ids)
                and str(value).strip().casefold() == "no"]
    text = str(justification or "").casefold()
    # Match direct denials of dated cues. A broad "not ... dated" window
    # falsely marked explanations such as "these modern signals do not negate
    # the dated cues" as denying datedness.
    denies_dated = bool(re.search(
        r"\bno\s+(?:concrete\s+)?(?:dated|legacy|outdated|old-fashioned)(?:[- ]design)?\s+(?:design\s+)?(?:cues|patterns|conventions)\b"
        r"|\b(?:absence|lack)\s+of\s+(?:concrete\s+)?(?:dated|legacy|outdated|old-fashioned)(?:[- ]design)?\s+(?:design\s+)?(?:cues|patterns|conventions)\b"
        r"|\bwithout\s+(?:any\s+)?(?:concrete\s+)?(?:dated|legacy|outdated|old-fashioned)(?:[- ]design)?\s+(?:design\s+)?(?:cues|patterns|conventions)\b"
        r"|\b(?:dated|legacy|outdated|old-fashioned)\s+(?:design\s+)?(?:cues|patterns|conventions)\s+(?:are|is)\s+not\s+(?:established|supported|present|visible)\b",
        text))
    affirms_dated = bool(re.search(
        r"\b(dated composition|dated convention|dated presentation|legacy pattern|outdated design|old-fashioned|skeuomorphic|beveled|image-sliced|ornamental illustrated logo)\b",
        text))
    specific_conflicts = []
    negative_patterns = {
        "legacy_navigation_controls": r"\b(navigation\s+controls?|nav\s+controls?|buttons?|menus?)\b",
        "legacy_typography_branding": r"\b(typography|font|branding|type spacing)\b",
        "legacy_section_presentation": r"\b(section presentation|service cards?|content blocks?)\b",
        "legacy_color_surface": r"\b(color|surface|palette|background)\b",
        "dated_graphics": r"\b(graphics|beveled|embossed|badges?|textures?|logos?)\b",
    }
    clauses = re.split(r"[.;\n]+", text)

    def affirms_dated_pattern(clause):
        dated_pattern = re.compile(
            r"\b(dated|legacy|outdated|old-fashioned|skeuomorphic|beveled|embossed|image-sliced)\b")
        for match in dated_pattern.finditer(clause):
            prefix = clause[max(0, match.start() - 72):match.start()]
            if re.search(r"\b(?:rather\s+than|instead\s+of|not|no|without)\b[^,;.!?]*$", prefix):
                continue
            return True
        return False

    for cue_id in dated_no:
        if cue_id.startswith("overall_visual_age_") and affirms_dated:
            specific_conflicts.append(cue_id)
            continue
        if cue_id.startswith("multiple_areas_dated_") and re.search(
                r"\b(across|multiple|several|recur|recurring)\b[^.\n]{0,100}\b(areas?|sections?|patterns?)\b", text):
            specific_conflicts.append(cue_id)
            continue
        pattern = next((value for prefix, value in negative_patterns.items()
                        if cue_id.startswith(prefix)), None)
        if pattern and any(
                re.search(pattern, clause) and affirms_dated_pattern(clause)
                for clause in clauses):
            specific_conflicts.append(cue_id)
    conflict = bool((dated_yes and denies_dated)
                    or (affirms_dated and not dated_yes)
                    or specific_conflicts)
    return {
        "status": "contradictory" if conflict else "consistent_or_unresolved",
        "reason": "narrative_structured_cue_conflict" if conflict else None,
        "structured_dated_yes": dated_yes,
        "structured_dated_no": dated_no,
        "narrative_denies_dated_patterns": denies_dated,
        "narrative_affirms_dated_patterns": affirms_dated,
        "specific_conflicting_cues": specific_conflicts,
    }


def _modern_design_evidence(cue_answers,cue_evidence,derived_signals):
 result=_design_evidence_validation(cue_answers,cue_evidence,derived_signals)
 return {"status":result["modern_status"],"supporting_cue_ids":result["modern_supporting_cue_ids"],
 "supporting_dimensions":result["modern_supporting_dimensions"],"named_area_count":len(result["modern_named_areas"]),
 "named_areas":result["modern_named_areas"],"dimensions_with_evidence":result["dimensions_with_evidence"]}

def _hero_clean_evidence_validation(derived_signals: dict, cue_answers: dict,
                                  cue_evidence: dict) -> dict:
    """Require current-run desktop/mobile hero, caption, OCR, and context evidence."""
    visual = derived_signals.get("hero_visual_evidence") or {}
    review = (derived_signals.get("image_evidence_review") or {}).get("hero_imagery") or {}
    if visual.get("status") != "captioned":
        return {"status": "blocked", "reason": "hero_visual_capture_not_captioned"}
    if str(cue_answers.get("no_hero_image", "")).casefold() != "no":
        return {"status": "blocked", "reason": "hero_presence_not_confirmed"}
    if str(cue_answers.get("hero_business_relevance_mismatch", "")).casefold() != "no":
        return {"status": "blocked", "reason": "hero_business_relevance_not_resolved"}
    required_clean_cues = (
        "hero_composition_fragmented", "hero_embedded_text_dominant",
        "hero_promo_overlay", "dated_nav_buttons", "image_text_obstruction",
    )
    unresolved = [cue_id for cue_id in required_clean_cues
                  if str(cue_answers.get(cue_id, "")).casefold() != "no"]
    if unresolved:
        return {"status": "blocked", "reason": "hero_visual_cues_unresolved",
                "unresolved_cues": unresolved}
    sources = {str(item.get("viewport")): item for item in visual.get("images") or []}
    reviewed = review.get("by_viewport") or {}
    relevance_note = str(cue_evidence.get("hero_business_relevance_mismatch") or "").casefold()
    supporting = {}
    quoted_caption_refs = []
    for viewport in ("desktop", "mobile"):
        source = sources.get(viewport) or {}
        measured = reviewed.get(viewport) or {}
        captions = [item for item in source.get("captions") or []
                    if item.get("status") == "complete" and str(item.get("caption") or "").strip()]
        whole = next((item for item in captions if item.get("region") == "whole"), None)
        area = measured.get("rendered_area_percent_of_viewport")
        if (source.get("capture_status") != "complete"
                or source.get("caption_status") != "complete"
                or measured.get("status") != "observed"
                or not whole
                or measured.get("ocr_status") != "complete"
                or not isinstance(area, (int, float)) or area < 4):
            return {"status": "blocked", "reason": "desktop_mobile_hero_evidence_incomplete",
                    "viewport": viewport}
        # The model's relevance rationale may quote the overlapping panel captions
        # rather than repeat the whole-image caption. Link at least one verbatim
        # current-run local caption to that rationale; validate both whole-image
        # captions independently against the structured per-viewport evidence below.
        for caption_item in source.get("captions") or []:
            caption = str(caption_item.get("caption") or "").strip()
            if (caption and caption_item.get("status") == "complete"
                    and caption.casefold() in relevance_note):
                quoted_caption_refs.append({
                    "viewport": viewport,
                    "region": str(caption_item.get("region") or "unknown"),
                    "caption": caption,
                })
        relevance = measured.get("service_relevance_evidence") or {}
        matched = relevance.get("matched_context_terms") or []
        if relevance.get("state") != "service_context_alignment_detected" or not matched:
            return {"status": "blocked", "reason": "hero_context_alignment_not_measured",
                    "viewport": viewport}
        supporting[viewport] = {
            "caption": str(whole.get("caption")).strip(),
            "rendered_area_percent": area,
            "ocr_word_box_area_percent": measured.get("ocr_word_box_area_percent"),
            "matched_context_terms": list(matched),
            "ocr_status": measured.get("ocr_status"),
            "rendered_box_px": measured.get("rendered_box_px"),
        }
    if not quoted_caption_refs:
        return {"status": "blocked", "reason": "hero_relevance_note_not_linked_to_local_caption"}
    note = (
        "Current-run desktop and mobile hero regions were both rendered, locally captioned, "
        "OCR-processed, and measured against the page's service context. "
        f'Desktop caption: "{supporting["desktop"]["caption"]}" '
        f'(rendered area {supporting["desktop"]["rendered_area_percent"]}% of viewport; '
        f'OCR word-box coverage {supporting["desktop"]["ocr_word_box_area_percent"]}%). '
        f'Mobile caption: "{supporting["mobile"]["caption"]}" '
        f'(rendered area {supporting["mobile"]["rendered_area_percent"]}% of viewport; '
        f'OCR word-box coverage {supporting["mobile"]["ocr_word_box_area_percent"]}%). '
        "Both captions have measured lexical alignment with visible business/service terms. "
        "All other observable hero cues were explicitly reviewed with no detected defect. "
        "This supports hero presence and relevance only; stock-photo provenance and aesthetic quality "
        "are not inferred from OCR/DOM/captions."
    )
    return {"status": "passed", "basis": "current_run_desktop_mobile_caption_ocr_dom_context",
            "supporting_viewports": supporting,
            "rationale_caption_refs": quoted_caption_refs, "evidence": note}


def _validated_replicate_mean_design_gate(factor: dict) -> dict | None:
    """Accept an aggregate design finding only when every selected replicate passed its own gate.

    Re-running cue validation against majority-merged answers and concatenated
    rationales can manufacture a contradiction that existed in no individual
    replicate. The selected replicate gates already evaluated each complete
    evidence record independently; preserve that provenance instead.
    """
    if not isinstance(factor, dict) or factor.get("source") != "replicate_mean":
        return None
    aggregation = factor.get("replicate_aggregation") or {}
    replicate_ids = aggregation.get("valid_replicates") or []
    required = aggregation.get("required_valid_replicates")
    if required is None:
        required = len(replicate_ids)
    gate_rows = aggregation.get("replicate_evidence_gates") or []
    if (not isinstance(required, int) or isinstance(required, bool) or required < 1
            or len(replicate_ids) != required or len(gate_rows) != required):
        return None
    by_id = {row.get("replicate"): row for row in gate_rows if isinstance(row, dict)}
    if set(by_id) != set(replicate_ids) or any(
        (by_id[rid].get("status") != "passed") for rid in replicate_ids
    ):
        return None
    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    confidence_values = [
        confidence_rank.get(str(by_id[rid].get("evidence_confidence") or "").casefold(), 0)
        for rid in replicate_ids
    ]
    confidence = ("high" if confidence_values and min(confidence_values) == 2
                  else "medium" if confidence_values and min(confidence_values) == 1
                  else "low")
    supporting = sorted({
        cue for rid in replicate_ids
        for cue in (by_id[rid].get("supporting_cue_ids") or [])
    })
    return {
        "status": "passed",
        "basis": "independent_selected_replicate_gate_consensus",
        "selected_replicate_ids": list(replicate_ids),
        "required_replicate_count": required,
        "replicate_gate_results": [
            {"replicate": rid, "status": by_id[rid].get("status"),
             "basis": by_id[rid].get("basis")}
            for rid in replicate_ids
        ],
        "supporting_cue_ids": supporting,
        "evidence_confidence": confidence,
        "note": "Each selected complete replicate independently passed the current-run design-freshness evidence gate. Aggregate cue voting and concatenated rationales are diagnostic only and are not revalidated as a synthetic replicate.",
    }


def apply_evidence_gates(replicates: list[dict], derived_signals: dict, interaction_evidence: dict | None = None) -> list[dict]:
    """Downgrade unsupported claims and reconcile readability by observed impact."""
    gates = []
    for replicate in replicates:
        factors = replicate.setdefault("factors", {})
        cue_answers = replicate.get("cue_answers") or {}
        cue_evidence = replicate.get("cue_evidence") or {}

        if interaction_evidence is not None:
            model_interaction = dict(factors.get("interactions") or {})
            functional_detail = str(interaction_evidence.get("evidence") or "").strip()
            model_detail = str(model_interaction.get("evidence") or "").strip()
            merged = dict(interaction_evidence)
            merged.update(model_interaction)
            merged["functional_evidence"] = interaction_evidence.get("functional_outcomes") or model_interaction.get("functional_evidence") or {}
            if interaction_evidence.get("state") == "not_applicable":
                # The DOM inventory is authoritative for applicability; an LLM
                # cannot make an empty control inventory applicable or vice versa.
                merged["state"] = "not_applicable"
                merged["severity"] = None
                merged["not_applicable_eligible"] = interaction_evidence.get("not_applicable_eligible") is True
                merged["functional_behavior_tested"] = interaction_evidence.get("functional_behavior_tested") is True
            if functional_detail and functional_detail not in model_detail:
                merged["evidence"] = (model_detail + " " + functional_detail).strip()[:2400]
            # The audit is shared across NIM replicates. When its bounded
            # browser-click sample is entirely successful, with no failed or
            # inconclusive actions, apply the rubric's clean-sample result
            # consistently even if a replicate omits the factor answer.
            outcomes = interaction_evidence.get("functional_outcomes") or {}
            tested = int(outcomes.get("tested_outcome_count") or 0)
            successes = int(outcomes.get("verified_success_count") or 0)
            failures = int(outcomes.get("verified_failure_count") or 0)
            inconclusive = int(outcomes.get("inconclusive_count") or 0) + int(outcomes.get("inconclusive_timeout_count") or 0)
            if tested >= 10 and successes == tested and failures == 0 and inconclusive == 0:
                merged["state"] = "assessed"
                merged["severity"] = "none"
                merged["functional_behavior_tested"] = True
                merged["evidence"] = (
                    f"Current-run safe browser audit verified {successes}/{tested} tested actions successful, "
                    "with 0 verified failures and 0 inconclusive outcomes. "
                    "This clean result applies only to the tested sample; untested controls and forms remain unverified. "
                    + functional_detail
                ).strip()[:2400]
                merged["evidence_gate"] = {
                    "status": "passed", "basis": "current_run_verified_clean_interaction_sample",
                    "tested_outcome_count": tested, "untested_controls_remain_unverified": True,
                }
            elif merged.get("state") == "assessed" and merged.get("severity") == "none":
                merged["state"] = "uncertain"
                merged["severity"] = None
                merged["evidence_gate"] = {
                    "status": "blocked", "reason": "interaction_sample_insufficient_for_clean_result",
                    "tested_outcome_count": tested, "verified_success_count": successes,
                    "verified_failure_count": failures, "inconclusive_count": inconclusive,
                    "minimum_clean_sample_size": 10,
                }
            factors["interactions"] = merged
        interaction = factors.get("interactions")
        if interaction and interaction.get("state") == "not_applicable" and not (
            interaction.get("not_applicable_eligible") is True
            and interaction.get("functional_behavior_tested") is False
        ):
            _uncertain(
                interaction, "interaction_not_applicable_without_empty_control_inventory",
                "Interactions may be not applicable only when the desktop and mobile DOM inventories both confirm that no relevant controls exist.",
            )

        image_bridge = (derived_signals.get("factor_evidence_bridge") or {}).get("image_quality") or {}
        image_reconciliation = image_bridge.get("eligibility_reconciliation") or {}
        image_asset_count = int(image_bridge.get("asset_count") or 0)
        image_candidate_count = int(image_bridge.get("asset_candidate_count") or 0)
        image_duplicate_count = int(image_bridge.get("asset_duplicate_content_count") or 0)
        image_terminal_missing_count = int(image_bridge.get("asset_terminal_missing_count") or 0)
        image_unresolved_error_count = int(
            image_bridge.get("asset_unresolved_retrieval_error_count",
                             image_bridge.get("asset_retrieval_error_count") or 0)
        )
        image_inventory_accounted_count = (
            image_asset_count + image_duplicate_count + image_terminal_missing_count
        )
        complete_no_content_image_inventory = (
            image_candidate_count > 0
            and image_inventory_accounted_count == image_candidate_count
            and int(image_bridge.get("review_eligible_asset_count") or 0) == 0
            and int(image_bridge.get("excluded_asset_count") or 0) == image_asset_count
            and image_unresolved_error_count == 0
            and image_reconciliation.get("status") == "reconciled"
        )
        if complete_no_content_image_inventory:
            quality = factors.setdefault("image_quality", {})
            quality.update({
                "state": "assessed", "severity": "none",
                "source": "complete_current_run_image_inventory",
                "evidence": (
                    f"Complete current-run image inventory accounted for {image_candidate_count} DOM references: "
                    f"{image_asset_count} unique retrieved assets, {image_duplicate_count} duplicate-content references, "
                    f"and {image_terminal_missing_count} confirmed HTTP 404 sources; "
                    f"0 eligible content images and {int(image_bridge.get('excluded_asset_count') or 0)} utility/decorative assets. "
                    "No unresolved retrieval errors remain. No content-image assets were present to assess; "
                    "hero presence and broken hero media are assessed separately."
                ),
            })
        for factor_name in ("hero_imagery", "image_quality", "readability", "layout_mobile"):
            value = factors.get(factor_name)
            evidence = str((value or {}).get("evidence") or "").strip().casefold()
            if value and value.get("state") == "assessed" and value.get("severity") == "none" and not (
                factor_name == "image_quality" and complete_no_content_image_inventory
            ) and (
                not evidence or "no positive cue" in evidence or "no evidence note" in evidence
                or evidence in {"none", "not provided", "no issues found"}
            ):
                _uncertain(
                    value, "clean_result_without_cue_level_evidence",
                    "A clean factor result requires affirmative evidence that the relevant checks were observable; an empty or generic no-positive-cue response is not proof of absence.",
                )

        hero = factors.get("hero_imagery")
        # Reconcile the deterministic current-run hero validation into the factor
        # record even when NIM abstained on the aggregate factor label. Promotion
        # is allowed only for a clean result and only after every observable cue
        # required by _hero_clean_evidence_validation is explicitly resolved.
        # generic_stock_photo is intentionally excluded: OCR/DOM/captions cannot
        # establish provenance, so that cue may remain not_visible without
        # blocking an otherwise complete presence/relevance assessment.
        if hero and hero.get("state") in {"assessed", "uncertain"} and hero.get("severity") in {None, "none"}:
            hero_validation = _hero_clean_evidence_validation(
                derived_signals, cue_answers, cue_evidence)
            replicate["hero_evidence_validation"] = {
                **(replicate.get("hero_evidence_validation") or {}),
                **hero_validation,
            }
            if hero_validation.get("status") != "passed":
                _uncertain(
                    hero, "hero_imagery_current_run_evidence_incomplete",
                    "A clean hero result requires observed desktop and mobile hero regions, complete local captions and OCR, measured service-context alignment, and explicit NO decisions for the other observable hero cues. Unresolved observable cues remain uncertain. Stock-photo provenance is not inferred from text-only evidence.",
                )
            else:
                hero["state"] = "assessed"
                hero["severity"] = "none"
                hero["source"] = "current_run_ocr_dom_caption_evidence"
                hero["evidence_gate"] = {
                    "status": "passed",
                    "basis": hero_validation["basis"],
                    "supporting_viewports": hero_validation["supporting_viewports"],
                }
                hero["evidence"] = hero_validation["evidence"]

        readability = factors.get("readability")
        if readability and readability.get("state") == "assessed":
            expected = classify_readability_severity(cue_answers, cue_evidence)
            positive = [key for key in READABILITY_CUES
                        if str(cue_answers.get(key, "")).strip().casefold() == "yes"]
            unsupported = [key for key in positive
                           if not str(cue_evidence.get(key) or "").strip()]
            if expected == "uncertain":
                _uncertain(
                    readability, "readability_scope_not_observable",
                    "The available cues do not establish whether readability was clean or defective. NOT_VISIBLE findings cannot be treated as clean.",
                )
            elif unsupported:
                _uncertain(
                    readability, "readability_positive_cue_missing_evidence",
                    "Positive readability cues require their own evidence note; unsupported claims cannot affect severity.",
                )
            else:
                prior = readability.get("severity")
                readability["severity"] = expected
                readability["evidence_gate"] = {
                    "status": "passed",
                    "basis": "primary_content_impact" if expected == "severe" else
                             "prominent_or_recurring_impact" if expected == "moderate" else
                             "localized_issue_or_observed_clean_state",
                    "supporting_cue_ids": positive,
                    "model_severity_before_reconciliation": prior,
                    "severity_reconciled": prior != expected,
                }

        design = factors.get("design_freshness")
        replicate_mean_design_gate = _validated_replicate_mean_design_gate(design)
        if replicate_mean_design_gate:
            design["evidence_gate"] = replicate_mean_design_gate
            design["evidence_confidence"] = replicate_mean_design_gate.get("evidence_confidence", design.get("evidence_confidence"))
        elif design and design.get("state") == "assessed":
            severity = design.get("severity")
            validation = _design_evidence_validation(cue_answers, cue_evidence, derived_signals)
            consistency = _design_narrative_consistency(
                cue_answers, replicate.get("design_freshness_justification"))
            visual_validation = derived_signals.get("image_informed_visual_validation") or {}
            paired_visual = (visual_validation.get("status") in {"validated", "paired_visual_reference_validated"}
                             and visual_validation.get("image_payloads_sent") is True
                             and bool(visual_validation.get("reference_id")))
            calibrated_modern = (paired_visual
                and (derived_signals.get("measured_design_style") or {}).get("calibration", {}).get("status") == "validated"
                and (derived_signals.get("measured_design_style") or {}).get("affirmative_modern_evidence", {}).get("status") == "sufficient")
            if consistency["status"] == "contradictory":
                validation["modern_status"] = "insufficient"
                validation["dated_status"] = "insufficient"
                calibrated_modern = False
            modern_ok = validation["modern_status"] == "sufficient" or calibrated_modern
            dated_ok = validation["dated_status"] == "sufficient"
            if consistency["status"] == "contradictory":
                _uncertain(design, "narrative_structured_cue_conflict",
                    "Structured dated-design cue answers conflict with the written design-age explanation. Neither representation may override the other; retain uncertainty.")
                design["evidence_gate"]["reconciliation"] = {
                    **validation, "narrative_consistency": consistency}
            elif validation["modern_supporting_cue_ids"] and validation["dated_supporting_cue_ids"]:
                _uncertain(design, "contradictory_modern_and_dated_design_evidence",
                    "Independent modern and dated claims both meet the same dimension-specific evidence threshold. The evidence conflicts; retain uncertainty rather than selecting the side with more affirmative cues.")
                design["evidence_gate"]["reconciliation"] = {**validation, "narrative_consistency": consistency}
            elif severity == "none" and not modern_ok:
                _uncertain(design, "no_affirmative_modern_design_evidence",
                    "A clean result requires at least three dimension-specific modern cues across three dimensions and two named areas, with measured evidence in at least four dimensions. Inventory coverage alone is not proof of modernity.")
                design["evidence_gate"]["reconciliation"] = validation
            elif severity != "none" and not dated_ok:
                mobile_responsive_no = str(cue_answers.get("modern_layout_responsive", "")).strip().casefold() == "no"
                reason = "mobile_responsiveness_is_not_design_age" if mobile_responsive_no else "dated_design_claim_not_grounded"
                _uncertain(design, reason,
                    "No sufficiently specific strong historical pattern was verified. Weak observations may corroborate a strong pattern but cannot establish datedness alone.")
                design["evidence_gate"]["reconciliation"] = validation
                design["evidence_gate"]["evidence_confidence"] = validation["dated_evidence_confidence"]
            else:
                design["evidence_confidence"] = "high" if severity == "none" else validation["dated_evidence_confidence"]
                design["evidence_gate"] = {"status":"passed",
                    "basis":("calibrated_modern_evidence" if severity=="none" and calibrated_modern and validation["modern_status"] != "sufficient" else "symmetric_dimension_specific_modern_evidence" if severity=="none" else "multiple_independent_strong_dated_patterns" if validation["dated_evidence_root_count"] > 1 else "strong_dated_pattern_with_corroboration" if validation["weak_dated_corroborator_count"] else "single_strong_dated_pattern"),
                    "supporting_cue_ids":validation["modern_supporting_cue_ids"] if severity=="none" else validation["dated_supporting_cue_ids"],
                    "reconciliation":validation}

        quality = factors.get("image_quality")
        if quality:
            image_bridge = (derived_signals.get("factor_evidence_bridge") or {}).get("image_quality") or {}
            reconciliation = image_bridge.get("eligibility_reconciliation") or {}
            asset_count = int(image_bridge.get("asset_count") or 0)
            eligible_count = int(image_bridge.get("review_eligible_asset_count") or 0)
            excluded_count = int(image_bridge.get("excluded_asset_count") or 0)
            retrieval_errors = int(image_bridge.get("asset_retrieval_error_count") or 0)
            candidate_count = int(image_bridge.get("asset_candidate_count") or 0)
            duplicate_count = int(image_bridge.get("asset_duplicate_content_count") or 0)
            terminal_missing_count = int(image_bridge.get("asset_terminal_missing_count") or 0)
            unresolved_errors = int(image_bridge.get(
                "asset_unresolved_retrieval_error_count", retrieval_errors
            ))
            complete_no_content_assets = (
                candidate_count > 0
                and asset_count + duplicate_count + terminal_missing_count == candidate_count
                and eligible_count == 0 and excluded_count == asset_count
                and unresolved_errors == 0 and reconciliation.get("status") == "reconciled"
            )
            if complete_no_content_assets and quality.get("state") == "assessed" and quality.get("severity") == "none":
                quality["evidence"] = (
                    f"Complete current-run image inventory accounted for {candidate_count} DOM references: "
                    f"{asset_count} unique retrieved assets, {duplicate_count} duplicate-content references, "
                    f"and {terminal_missing_count} confirmed HTTP 404 sources. "
                    f"There were 0 eligible content images and {excluded_count} utility/decorative assets, "
                    "with no unresolved retrieval errors. There were no content-image assets on which to assess "
                    "technical or aesthetic quality; hero presence and broken hero media are assessed separately."
                )
                quality["evidence_gate"] = {
                    "status": "passed", "basis": "complete_inventory_no_eligible_content_images",
                    "asset_count": asset_count, "eligible_content_asset_count": 0,
                    "excluded_utility_asset_count": excluded_count,
                    "duplicate_content_reference_count": duplicate_count,
                    "confirmed_missing_source_count": terminal_missing_count,
                    "unresolved_retrieval_error_count": 0,
                }
            elif quality.get("state") == "assessed":
                quality_validation = (derived_signals.get("image_region_metrics") or {}).get(
                    "quality_validation", {}
                )
                if quality_validation.get("status") != "calibrated":
                    _uncertain(
                        quality, "image_quality_not_calibrated",
                        "Sharpness, upscaling, color and edge metrics are screening proxies; semantic relevance and aesthetic quality have not been validated against labeled examples.",
                    )
                else:
                    quality["evidence_gate"] = {
                        "status": "passed", "basis": "calibrated_local_image_quality_validation"
                    }

        for factor_name in REQUIRED_FACTORS:
            value = factors.get(factor_name)
            if value is None:
                factors[factor_name] = {
                    "state": "uncertain", "severity": None, "source": "evidence_gate",
                    "evidence": "Required factor was not returned by the OCR assessment.",
                    "evidence_gate": {"status": "blocked", "reason": "factor_missing"},
                }

        not_applicable = [
            name for name in OPTIONAL_FACTORS
            if name == "interactions" and factors.get(name, {}).get("state") == "not_applicable"
            and factors.get(name, {}).get("severity") is None
            and factors.get(name, {}).get("not_applicable_eligible") is True
        ]
        blocked = [
            name for name in REQUIRED_FACTORS
            if name not in factors or factors[name].get("state") != "assessed"
            or factors[name].get("severity") not in VALID_SEVERITIES
        ]
        optional_assessed = [
            name for name in OPTIONAL_FACTORS
            if factors.get(name, {}).get("state") == "assessed"
            and factors.get(name, {}).get("severity") in VALID_SEVERITIES
        ]
        optional_unassessed = [
            name for name in OPTIONAL_FACTORS
            if name not in optional_assessed and name not in not_applicable
        ]
        replicate["evidence_coverage"] = {
            "required_factor_count": len(REQUIRED_FACTORS),
            "assessed_factor_count": len(REQUIRED_FACTORS) - len(blocked),
            "assessed_factors": [name for name in REQUIRED_FACTORS if name not in blocked],
            "optional_factor_count": len(OPTIONAL_FACTORS),
            "optional_assessed_factors": optional_assessed,
            "optional_unassessed_factors": optional_unassessed,
            "not_applicable_factors": not_applicable,
            "blocked_factors": blocked,
            "score_eligible": not blocked,
        }
        gates.append({"replicate": replicate.get("replicate"), **replicate["evidence_coverage"]})
    return gates

def score_replicate(replicate: dict, factor_max: dict, severity_points: dict,
                    design_points: dict, interaction_points: dict) -> dict:
    """Return a partial diagnostic for transparency, but no score without full factor coverage."""
    factors = replicate.get("factors") or {}
    assessed = {
        name: value for name, value in factors.items()
        if name in factor_max and value.get("state") == "assessed"
        and value.get("severity") in severity_points
    }
    points = sum(
        (design_points[value["severity"]] if name == "design_freshness" else
         interaction_points[value["severity"]] if name == "interactions" else
         severity_points[value["severity"]])
        for name, value in assessed.items()
    )
    capacity = sum(factor_max[name] for name in assessed)
    partial_score = round(100 * points / capacity, 1) if capacity else None
    coverage = replicate.get("evidence_coverage") or {}
    required_assessed = all(name in assessed for name in REQUIRED_FACTORS)
    eligible = bool(coverage.get("score_eligible")) and required_assessed
    return {
        "score": partial_score if eligible else None,
        "partial_score": partial_score,
        "score_status": "eligible" if eligible else "withheld_insufficient_evidence",
        "assessed_factor_count": len(assessed),
        "required_factor_count": len(REQUIRED_FACTORS),
        "assessed_factors": sorted(assessed),
        "excluded_factors": sorted(name for name in (*REQUIRED_FACTORS, *OPTIONAL_FACTORS) if name not in assessed),
        "optional_unassessed_factors": list(coverage.get("optional_unassessed_factors") or []),
        "scored_points": points,
        "available_points": capacity,
    }
