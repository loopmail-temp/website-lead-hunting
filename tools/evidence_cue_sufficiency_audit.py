#!/usr/bin/env python3
"""Offline cue-by-cue evidence sufficiency audit for full vs reduced packets."""
from __future__ import annotations
import argparse, json
from pathlib import Path

# This is the active OCR rubric inventory: v9 non-freshness groups, v10
# desktop/mobile freshness groups, and OCR rubric v1 additions/overrides.
GROUPS = {
 "design_freshness_desktop": ("design_freshness", [
  "overall_visual_age_desktop","legacy_typography_branding_desktop","legacy_navigation_controls_desktop",
  "legacy_section_presentation_desktop","legacy_color_surface_desktop","visual_inconsistency_desktop","multiple_areas_dated_desktop"],
  ["design_freshness_evidence.dimensions","derived_visual_signals.measured_design_style","browser_dom_ground_truth.desktop.text_blocks","navigation_quality_evidence.by_viewport.desktop"],
  ["design_freshness_evidence.dimensions","factor_evidence.derived_visual_signals.measured_design_style","browser_dom_ground_truth.desktop.text_blocks","navigation_quality_evidence.by_viewport.desktop"],
  "Requires measured evidence across multiple named areas; a field inventory alone is not a dated-design verdict."),
 "design_freshness_mobile": ("design_freshness", [
  "overall_visual_age_mobile","legacy_typography_branding_mobile","legacy_navigation_controls_mobile",
  "legacy_section_presentation_mobile","legacy_color_surface_mobile","visual_inconsistency_mobile","multiple_areas_dated_mobile"],
  ["design_freshness_evidence.dimensions","derived_visual_signals.measured_design_style","browser_dom_ground_truth.mobile.text_blocks","navigation_quality_evidence.by_viewport.mobile"],
  ["design_freshness_evidence.dimensions","factor_evidence.derived_visual_signals.measured_design_style","browser_dom_ground_truth.mobile.text_blocks","navigation_quality_evidence.by_viewport.mobile"],
  "Requires measured evidence across multiple named areas; a field inventory alone is not a dated-design verdict."),
 "readability": ("readability", [
  "small_body_text","low_contrast_text","dense_paragraphs","recurring_readability_problem","bottom_dark_text_legibility",
  "mobile_headline_clipping","accessibility_widget_obstruction","primary_content_substantially_unreadable","prominent_content_readability_problem"],
  ["views.*.ocr_text","views.*.typography","browser_dom_ground_truth.*.text_blocks","browser_dom_ground_truth.*.sections","ocr_structural_checks.*.headings","ocr_structural_checks.*.accessibility_overlaps"],
  ["views.*.ocr_text","views.*.typography","browser_dom_ground_truth.*.text_blocks","browser_dom_ground_truth.*.sections","ocr_structural_checks.*.headings","ocr_structural_checks.*.accessibility_overlaps"],
  "Accessibility obstruction specifically needs widget and content rectangles; OCR text alone cannot establish overlap."),
 "layout_mobile": ("layout_mobile", [
  "mobile_horizontal_clipping","small_tap_targets","horizontal_scroll_needed","navigation_usability_failure","scroll_navigation_glitch",
  "mobile_navigation_clipped","responsive_header_hitbox_overlap","mobile_menu_layout_failure","severe_mobile_failure",
  "mobile_headline_clipping_layout","accessibility_widget_obstruction_layout","bootstrap_integrity_failure"],
  ["mobile_layout_geometry","phase1_layout_diagnostics.profiles","navigation_quality_evidence.by_viewport.mobile",
   "navigation_quality_evidence.by_viewport.desktop","mobile_navigation_interaction","views.mobile_top","views.mobile_scroll_sequence",
   "ocr_structural_checks.mobile"],
  ["mobile_layout_geometry","phase1_layout_diagnostics.profiles","navigation_quality_evidence.by_viewport.mobile",
   "navigation_quality_evidence.by_viewport.desktop","mobile_navigation_interaction","views.mobile_top","views.mobile_scroll_sequence",
   "ocr_structural_checks.mobile"],
  "Touch-target and responsive-header findings need compact Phase 1 target geometry; menu-layout requires a verified expanded state."),
 "hero_imagery": ("hero_imagery", [
  "generic_stock_photo","no_hero_image","hero_promo_overlay","dated_nav_buttons","image_text_obstruction",
  "hero_business_relevance_mismatch","hero_composition_fragmented","hero_embedded_text_dominant"],
  ["factor_evidence_bridge.hero_imagery","views.desktop_top","views.mobile_top","navigation_quality_evidence.by_viewport.desktop",
   "phase1_layout_diagnostics.profiles"],
  ["factor_evidence.factor_evidence_bridge.hero_imagery","views.desktop_top","views.mobile_top",
   "navigation_quality_evidence.by_viewport.desktop","phase1_layout_diagnostics.profiles"],
  "Generic-stock provenance is not inferable from captions, OCR, filenames, or DOM alone."),
 "page_flow": ("layout_mobile", ["large_blank_section_gap"],
  ["browser_dom_ground_truth.desktop.sections","browser_dom_ground_truth.mobile.sections","phase1_layout_diagnostics.profiles"],
  ["browser_dom_ground_truth.desktop.sections","browser_dom_ground_truth.mobile.sections","phase1_layout_diagnostics.profiles"],
  "Section boxes and landmarks support spacing checks; do not infer a gap from page length alone."),
 "image_quality": ("image_quality", [
  "blurry_images","inconsistent_imagery","blank_logo_content_placeholders","large_blank_placeholder_module","dominant_blank_hero_placeholder"],
  ["factor_evidence_bridge.image_quality.content_asset_evidence","factor_evidence_bridge.image_quality.rendered_regions",
   "derived_visual_signals.image_region_metrics","factor_evidence_bridge.hero_imagery"],
  ["factor_evidence.factor_evidence_bridge.image_quality.content_asset_evidence","factor_evidence.factor_evidence_bridge.image_quality.rendered_regions",
   "derived_image_region_metrics","factor_evidence.factor_evidence_bridge.hero_imagery"],
  "Technical CV measurements are screening evidence, not an aesthetic-quality judgment."),
 "broken_images": ("broken_images", ["visible_broken_images","multiple_visible_broken_images"],
  ["browser_dom_ground_truth.desktop.images","browser_dom_ground_truth.mobile.images",
   "browser_dom_ground_truth.desktop.failed_image_count","browser_dom_ground_truth.mobile.failed_image_count"],
  ["browser_dom_ground_truth.desktop.images","browser_dom_ground_truth.mobile.images",
   "browser_dom_ground_truth.desktop.failed_image_count","browser_dom_ground_truth.mobile.failed_image_count"],
  "Only visible, source-attributed failures support a broken-image finding; pending/transient failures do not."),
 "screenshot_freshness": ("design_freshness", ["outdated_copyright_footer_visual"],
  ["views.desktop_bottom_text_detail.ocr_text","views.mobile_bottom_text_detail.ocr_text",
   "browser_dom_ground_truth.desktop.footer_text","browser_dom_ground_truth.mobile.footer_text"],
  ["views.desktop_bottom_text_detail.ocr_text","views.mobile_bottom_text_detail.ocr_text",
   "browser_dom_ground_truth.desktop.footer_text","browser_dom_ground_truth.mobile.footer_text"],
  "Copyright year is a secondary technical cue, not proof of an outdated visual identity."),
 "design_freshness_modern_evidence": ("design_freshness", [
  "modern_hierarchy_coherent","modern_typography_coherent","modern_component_system_consistent",
  "modern_layout_responsive","modern_color_system_coherent","modern_presentation_coherent"],
  ["design_freshness_evidence.dimensions","design_freshness_evidence.evaluation_dimensions",
   "browser_dom_ground_truth.desktop.text_blocks","browser_dom_ground_truth.mobile.text_blocks",
   "browser_dom_ground_truth.desktop.sections","browser_dom_ground_truth.mobile.sections"],
  ["design_freshness_evidence.dimensions","design_freshness_evidence.evaluation_dimensions",
   "browser_dom_ground_truth.desktop.text_blocks","browser_dom_ground_truth.mobile.text_blocks",
   "browser_dom_ground_truth.desktop.sections","browser_dom_ground_truth.mobile.sections"],
  "Modern-positive cues require affirmative measurements in distinct dimensions and named areas.")
}

KNOWN_UNASSESSABLE = {
 "generic_stock_photo": "No independent image provenance or human-reference evidence is present; captions do not establish stock-photo origin.",
 "blank_logo_content_placeholders": "The text-only packet has no explicit empty-slot detector or raw screenshot evidence for proving a visible placeholder grid.",
 "large_blank_placeholder_module": "The text-only packet has no explicit DOM/pixel measurement identifying an empty media module interrupting content.",
 "mobile_menu_layout_failure": "The mobile navigation control was tapped, but expanded_state is unverified and no expanded menu geometry/OCR was captured."
}

def _walk(obj, parts):
    if not parts: return [obj]
    head, *tail = parts
    if head == "*":
        vals = obj.values() if isinstance(obj,dict) else obj if isinstance(obj,list) else []
        out=[]
        for value in vals: out.extend(_walk(value,tail))
        return out
    if isinstance(obj,dict) and head in obj: return _walk(obj[head],tail)
    return []

def has_path(obj, path):
    return bool(_walk(obj,path.split(".")))

def audit(full, reduced):
    rows=[]
    for group,(factor,cues,full_paths,reduced_paths,rationale) in GROUPS.items():
        full_missing=[x for x in full_paths if not has_path(full,x)]
        reduced_missing=[x for x in reduced_paths if not has_path(reduced,x)]
        for cue in cues:
            if cue in KNOWN_UNASSESSABLE:
                status="unassessable_in_both"
                reason=KNOWN_UNASSESSABLE[cue]
            elif full_missing:
                status="source_packet_insufficient"
                reason="Required source path(s) absent from full packet: "+", ".join(full_missing)
            elif reduced_missing:
                status="lost_in_reduction"
                reason="Required path(s) retained in full packet but absent from reduced packet: "+", ".join(reduced_missing)
            else:
                status="retained_structural_coverage"
                reason="Mapped source paths exist in both packets. Human review must still verify that the values support this cue and preserve viewport/area provenance."
            rows.append({"cue_id":cue,"factor":factor,"group":group,"status":status,
                         "full_packet_paths":full_paths,"reduced_packet_paths":reduced_paths,
                         "evidence_rationale":rationale,"assessment_note":reason})
    counts={}
    for row in rows: counts[row["status"]]=counts.get(row["status"],0)+1
    return {"schema_version":"cue-sufficiency-audit-v1","cue_count":len(rows),"status_counts":counts,
            "all_cues_mapped":len(rows)==58,"cue_rows":rows,
            "factor_level_evidence":{"interactions":{
              "full_packet_paths":["interaction_functional_audit.outcome_classification","interaction_functional_audit.viewports"],
              "reduced_packet_paths":["factor_evidence.interaction_functional_audit.outcome_classification","factor_evidence.interaction_functional_audit.viewports"],
              "status":"retained_structural_coverage",
              "note":"Factor-level interaction assessment is separate from the CUE_QUESTIONS inventory; preserve verified success, verified failure, inconclusive timeout, and untested-control boundaries."}},
            "method_limit":"Path presence is only a structural audit. It is not semantic proof that each value is sufficient to answer the cue. Known unassessable cues are explicitly withheld from NO/YES inference."}

def main():
    p=argparse.ArgumentParser();p.add_argument("--full",required=True,type=Path);p.add_argument("--reduced",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    result=audit(json.loads(a.full.read_text(encoding="utf-8")),json.loads(a.reduced.read_text(encoding="utf-8")))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"event":"cue_sufficiency_audit_complete","cue_count":result["cue_count"],"status_counts":result["status_counts"],"all_cues_mapped":result["all_cues_mapped"],"nim_requests_made":0,"scores_produced":0},ensure_ascii=False))
    return 0 if result["all_cues_mapped"] else 2
if __name__=="__main__": raise SystemExit(main())
