#!/usr/bin/env python3
"""Structural cue-path inventory only. Not a semantic or value-level sufficiency verdict."""
from __future__ import annotations
import argparse, json
from pathlib import Path

# Active rubric inventory: v9 non-freshness groups, v10 desktop/mobile freshness
# groups, and OCR rubric v1 additions/overrides. Interaction is a factor-level
# review, not a CUE_QUESTIONS item.
CUE_GROUPS = {
 "design_freshness_desktop":("design_freshness",["overall_visual_age_desktop","legacy_typography_branding_desktop","legacy_navigation_controls_desktop","legacy_section_presentation_desktop","legacy_color_surface_desktop","visual_inconsistency_desktop","multiple_areas_dated_desktop"]),
 "design_freshness_mobile":("design_freshness",["overall_visual_age_mobile","legacy_typography_branding_mobile","legacy_navigation_controls_mobile","legacy_section_presentation_mobile","legacy_color_surface_mobile","visual_inconsistency_mobile","multiple_areas_dated_mobile"]),
 "readability":("readability",["small_body_text","low_contrast_text","dense_paragraphs","recurring_readability_problem","bottom_dark_text_legibility","mobile_headline_clipping","accessibility_widget_obstruction","primary_content_substantially_unreadable","prominent_content_readability_problem"]),
 "layout_mobile":("layout_mobile",["mobile_horizontal_clipping","small_tap_targets","horizontal_scroll_needed","navigation_usability_failure","scroll_navigation_glitch","mobile_navigation_clipped","responsive_header_hitbox_overlap","mobile_menu_layout_failure","severe_mobile_failure","mobile_headline_clipping_layout","accessibility_widget_obstruction_layout","bootstrap_integrity_failure"]),
 "hero_imagery":("hero_imagery",["generic_stock_photo","no_hero_image","hero_promo_overlay","dated_nav_buttons","image_text_obstruction","hero_business_relevance_mismatch","hero_composition_fragmented","hero_embedded_text_dominant"]),
 "page_flow":("layout_mobile",["large_blank_section_gap"]),
 "image_quality":("image_quality",["blurry_images","inconsistent_imagery","blank_logo_content_placeholders","large_blank_placeholder_module","dominant_blank_hero_placeholder"]),
 "broken_images":("broken_images",["visible_broken_images","multiple_visible_broken_images"]),
 "screenshot_freshness":("design_freshness",["outdated_copyright_footer_visual"]),
 "design_freshness_modern_evidence":("design_freshness",["modern_hierarchy_coherent","modern_typography_coherent","modern_component_system_consistent","modern_layout_responsive","modern_color_system_coherent","modern_presentation_coherent"])
}
KNOWN_UNASSESSABLE = {
 "generic_stock_photo":"No independent image provenance or human-reference evidence is present; captions do not establish stock-photo origin.",
 "blank_logo_content_placeholders":"The text-only packet has no explicit empty-slot detector or raw screenshot evidence for proving a visible placeholder grid.",
 "large_blank_placeholder_module":"The text-only packet has no explicit DOM/pixel measurement identifying an empty media module interrupting content.",
 "mobile_menu_layout_failure":"The mobile navigation control was tapped, but expanded_state is unverified and no expanded menu geometry/OCR was captured.",
 "mobile_navigation_clipped":"The mobile navigation remained collapsed; without verified expanded-state geometry/OCR, the link row cannot be checked for clipping or reachability."
}

def paths_for(group,cue):
    # Return distinct source paths for the actual cue, not every field in its group.
    if group in ("design_freshness_desktop", "design_freshness_mobile"):
        vp = "desktop" if group.endswith("desktop") else "mobile"
        views = (["desktop_top", "desktop_mid", "desktop_lower", "desktop_bottom"]
                 if vp == "desktop" else
                 ["mobile_top", "mobile_mid", "mobile_lower", "mobile_bottom"])
        ocr = [f"views.{view}.ocr_text" for view in views]
        if cue in ("overall_visual_age_desktop", "overall_visual_age_mobile",
                   "multiple_areas_dated_desktop", "multiple_areas_dated_mobile"):
            p = ["design_freshness_evidence.dimensions"] + ocr + [
                f"browser_dom_ground_truth.{vp}.sections"]
        elif cue in ("legacy_typography_branding_desktop", "legacy_typography_branding_mobile"):
            p = ocr + [f"browser_dom_ground_truth.{vp}.headings"]
        elif cue in ("legacy_navigation_controls_desktop", "legacy_navigation_controls_mobile"):
            p = [f"navigation_quality_evidence.by_viewport.{vp}.roots",
                 f"navigation_quality_evidence.by_viewport.{vp}.controls"] + ocr[:1]
        elif cue in ("legacy_section_presentation_desktop", "legacy_section_presentation_mobile"):
            p = [f"browser_dom_ground_truth.{vp}.sections"] + ocr
        elif cue in ("legacy_color_surface_desktop", "legacy_color_surface_mobile"):
            p = ["factor_evidence.derived_visual_signals.measured_design_style",
                 "design_freshness_evidence.dimensions"]
        else:
            p = ["design_freshness_evidence.dimensions"] + ocr
        return p, p
    if group=="design_freshness_modern_evidence":
        p = [
            "design_freshness_evidence.dimensions",
            "browser_dom_ground_truth.desktop.headings",
            "browser_dom_ground_truth.desktop.sections",
            "browser_dom_ground_truth.mobile.headings",
            "browser_dom_ground_truth.mobile.sections",
        ]
        return p,p
    if group=="readability":
        text = "browser_dom_ground_truth.*.text_blocks.*.text"
        if cue=="small_body_text":
            p=["views.*.typography.font_size","views.*.typography.line_height"]
        elif cue=="low_contrast_text":
            p=["views.desktop_bottom_text_detail.ocr_text",
               "views.mobile_bottom_text_detail.ocr_text",
               "browser_dom_ground_truth.*.text_blocks.*.color",
               "browser_dom_ground_truth.*.text_blocks.*.background_color",
               "browser_dom_ground_truth.*.text_blocks.*.contrast_ratio"]
        elif cue=="dense_paragraphs":
            p=[text,"browser_dom_ground_truth.*.sections.*.name"]
        elif cue=="recurring_readability_problem":
            p=[text,"browser_dom_ground_truth.*.sections.*.name"]
        elif cue=="bottom_dark_text_legibility":
            p=["views.desktop_bottom_text_detail.ocr_text",
               "views.mobile_bottom_text_detail.ocr_text",
               "browser_dom_ground_truth.*.text_blocks.*.color",
               "browser_dom_ground_truth.*.text_blocks.*.background_color"]
        elif cue=="mobile_headline_clipping":
            p=["ocr_structural_checks.mobile.headings",
               "ocr_structural_checks.mobile.mobile_headline_clipping_candidates"]
        elif cue=="accessibility_widget_obstruction":
            p=["ocr_structural_checks.mobile.floating_accessibility_candidates",
               "ocr_structural_checks.mobile.accessibility_overlaps"]
        else:
            p=["views.*.ocr_text",text,"browser_dom_ground_truth.*.sections.*.name"]
        return p,p
    if group=="layout_mobile":
        if cue in ("mobile_horizontal_clipping","horizontal_scroll_needed"):
            p=["mobile_layout_geometry","browser_dom_ground_truth.mobile.document"]; return p,p
        if cue=="small_tap_targets":
            return (["phase1_layout_diagnostics.profiles.*.touch_target_summary","phase1_layout_diagnostics.profiles.*.interactive_targets"],
                    ["phase1_layout_diagnostics.profiles.*.touch_target_summary","phase1_layout_diagnostics.profiles.*.below_threshold_or_blocked_targets"])
        if cue in ("navigation_usability_failure","scroll_navigation_glitch"):
            p=["views.desktop_scroll_sequence.ocr_text","views.mobile_scroll_sequence.ocr_text"]; return p,p
        if cue=="mobile_navigation_clipped":
            p=["views.mobile_top.ocr_text","views.mobile_mid.ocr_text","views.mobile_lower.ocr_text","views.mobile_bottom.ocr_text","navigation_quality_evidence.by_viewport.mobile"]; return p,p
        if cue=="responsive_header_hitbox_overlap":
            return (["phase1_layout_diagnostics.profiles.*.interactive_targets","phase1_layout_diagnostics.profiles.*.overlap_samples"],
                    ["phase1_layout_diagnostics.profiles.*.header_target_geometry","phase1_layout_diagnostics.profiles.*.header_overlap_samples"])
        if cue=="mobile_menu_layout_failure":
            p=["mobile_navigation_interaction.expanded_state","mobile_navigation_interaction.submenu_states"]; return p,p
        if cue=="severe_mobile_failure":
            p=["views.mobile_top.ocr_text","views.mobile_mid.ocr_text","ocr_structural_checks.mobile.important_elements","phase1_layout_diagnostics.profiles.*.landmarks"]; return p,p
        if cue=="mobile_headline_clipping_layout":
            p=["ocr_structural_checks.mobile.headings","ocr_structural_checks.mobile.mobile_headline_clipping_candidates"]; return p,p
        if cue=="accessibility_widget_obstruction_layout":
            p=["ocr_structural_checks.mobile.floating_accessibility_candidates","ocr_structural_checks.mobile.accessibility_overlaps"]; return p,p
        if cue=="bootstrap_integrity_failure":
            p=["ocr_structural_checks.mobile.bootstrap_dependency_evidence","ocr_structural_checks.mobile.bootstrap_integrity_state","ocr_structural_checks.mobile.bootstrap_resource_entries"]; return p,p
    if group=="hero_imagery":
        if cue=="generic_stock_photo": p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop.captions","factor_evidence_bridge.hero_imagery.by_viewport.mobile.captions"]
        elif cue=="no_hero_image": p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop","factor_evidence_bridge.hero_imagery.by_viewport.mobile","derived_visual_signals.hero_render"]
        elif cue=="hero_promo_overlay": p=["views.desktop_top.ocr_text","views.mobile_top.ocr_text","factor_evidence_bridge.hero_imagery.by_viewport.desktop.ocr_text"]
        elif cue=="dated_nav_buttons": p=["navigation_quality_evidence.by_viewport.desktop.roots"]
        elif cue=="image_text_obstruction": p=["views.desktop_top.ocr_text","views.mobile_top.ocr_text","phase1_layout_diagnostics.profiles.*.landmarks"]
        elif cue=="hero_business_relevance_mismatch": p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop.service_relevance_evidence","factor_evidence_bridge.hero_imagery.by_viewport.mobile.service_relevance_evidence"]
        elif cue=="hero_composition_fragmented": p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop.captions_by_region","factor_evidence_bridge.hero_imagery.by_viewport.desktop.composition_evidence"]
        else: p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop.ocr_text","factor_evidence_bridge.hero_imagery.by_viewport.desktop.ocr_word_box_area_percent","factor_evidence_bridge.hero_imagery.by_viewport.mobile.ocr_word_box_area_percent"]
        rp=[x.replace("factor_evidence_bridge.hero_imagery","factor_evidence.factor_evidence_bridge.hero_imagery").replace("derived_visual_signals.hero_render","factor_evidence.derived_visual_signals.hero_render") for x in p]
        return p,rp
    if group=="page_flow":
        p=["browser_dom_ground_truth.desktop.sections","browser_dom_ground_truth.mobile.sections"]; return p,p
    if group=="image_quality":
        if cue in ("blurry_images","inconsistent_imagery"):
            p=["factor_evidence_bridge.image_quality.content_asset_evidence","factor_evidence_bridge.image_quality.rendered_regions"]
        else:
            p=["factor_evidence_bridge.hero_imagery.by_viewport.desktop","factor_evidence_bridge.hero_imagery.by_viewport.mobile","derived_visual_signals.hero_render"]
        rp=[x.replace("factor_evidence_bridge.","factor_evidence.factor_evidence_bridge.").replace("derived_visual_signals.hero_render","factor_evidence.derived_visual_signals.hero_render") for x in p]
        return p,rp
    if group=="broken_images":
        fp=["browser_dom_ground_truth.desktop.images","browser_dom_ground_truth.mobile.images","browser_dom_ground_truth.desktop.failed_image_count","browser_dom_ground_truth.mobile.failed_image_count"]
        rp=["browser_dom_ground_truth.desktop.failed_image_records","browser_dom_ground_truth.mobile.failed_image_records","browser_dom_ground_truth.desktop.failed_image_count","browser_dom_ground_truth.mobile.failed_image_count"]
        return fp,rp
    if group=="screenshot_freshness":
        p=["views.desktop_bottom_text_detail.ocr_text","views.mobile_bottom_text_detail.ocr_text","browser_dom_ground_truth.desktop.footer_text","browser_dom_ground_truth.mobile.footer_text"]; return p,p
    raise KeyError((group,cue))

def _walk(obj,parts):
    if not parts:return [obj]
    head,*tail=parts
    if head=="*":
        vals=obj.values() if isinstance(obj,dict) else obj if isinstance(obj,list) else []
        return [v for x in vals for v in _walk(x,tail)]
    if isinstance(obj,dict) and head in obj:return _walk(obj[head],tail)
    return []
def has_path(obj,path): return bool(_walk(obj,path.split(".")))

def audit(full,reduced):
    rows=[]
    for group,(factor,cues) in CUE_GROUPS.items():
        for cue in cues:
            full_paths,reduced_paths=paths_for(group,cue)
            full_missing=[x for x in full_paths if not has_path(full,x)]
            reduced_missing=[x for x in reduced_paths if not has_path(reduced,x)]
            if cue in KNOWN_UNASSESSABLE: status="unassessable_in_both"; reason=KNOWN_UNASSESSABLE[cue]
            elif full_missing: status="source_packet_insufficient"; reason="Full packet lacks: "+", ".join(full_missing)
            elif reduced_missing: status="lost_in_reduction"; reason="Reduced packet lacks: "+", ".join(reduced_missing)
            else: status="structural_paths_present_only"; reason="Mapped cue-specific paths exist in both packets. This is not evidence sufficiency or decision readiness; consult the artifact-specific value-level review."
            rows.append({"cue_id":cue,"factor":factor,"group":group,"status":status,
                         "full_packet_paths":full_paths,"reduced_packet_paths":reduced_paths,"assessment_note":reason})
    counts={}
    for row in rows: counts[row["status"]]=counts.get(row["status"],0)+1
    return {"schema_version":"cue-sufficiency-audit-v2","cue_count":len(rows),"status_counts":counts,
      "all_cues_mapped":len(rows)==58,"cue_rows":rows,
      "factor_level_evidence":{"interactions":{
       "full_packet_paths":["factor_evidence_bridge.interactions.outcome_classification","factor_evidence_bridge.interactions.viewports"],
       "reduced_packet_paths":["factor_evidence.factor_evidence_bridge.interactions.outcome_classification","factor_evidence.factor_evidence_bridge.interactions.viewports"],
       "status":"retained_structural_coverage",
       "note":"Interaction factor is separate from CUE_QUESTIONS. Preserve verified success, verified failure, inconclusive timeout, and untested-control boundaries."}},
      "method_limit":"Path presence is a structural check only. It does not verify measurement values, named areas, viewport provenance, calibration, semantic relevance, or decision readiness. Consult the artifact-specific value-level review before treating any cue as assessable."}

def main():
    p=argparse.ArgumentParser();p.add_argument("--full",required=True,type=Path);p.add_argument("--reduced",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    result=audit(json.loads(a.full.read_text(encoding="utf-8")),json.loads(a.reduced.read_text(encoding="utf-8")))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"event":"cue_sufficiency_audit_complete","cue_count":result["cue_count"],"status_counts":result["status_counts"],"all_cues_mapped":result["all_cues_mapped"],"nim_requests_made":0,"scores_produced":0},ensure_ascii=False))
    return 0 if result["all_cues_mapped"] else 2
if __name__=="__main__": raise SystemExit(main())
