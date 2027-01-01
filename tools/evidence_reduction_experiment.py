#!/usr/bin/env python3
"""Offline, score-neutral factor-oriented evidence reduction experiment."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from evidence_value_refinement import build_value_refinement

VIEWS = ("desktop_top","desktop_mid","desktop_lower","desktop_bottom","mobile_top","mobile_mid","mobile_lower","mobile_bottom","desktop_scroll_sequence","mobile_scroll_sequence","desktop_bottom_text_detail","mobile_bottom_text_detail")
REQUIRED = ("hero_imagery","design_freshness","readability","layout_mobile","broken_images")
OPTIONAL = ("image_quality","interactions")

def pick(obj, keys):
    return {k: obj[k] for k in keys if isinstance(obj,dict) and k in obj}

def compact_view(v):
    out=pick(v,("view","dimensions_px","ocr_text","regional_ocr_text","ocr_word_count","ocr_mean_confidence","typography","pixel_metrics","limits"))
    crops=[pick(x,("crop_id","bounds_px","ocr_text","ocr_word_count","ocr_mean_confidence","viewport_px","parent_view")) for x in v.get("regional_crops",[])]
    if crops: out["regional_crops"]=crops
    return out

def compact_dom(s):
    out=pick(s,("title","url","viewport","layout_viewport","visual_viewport","device_pixel_ratio","document","body_background","footer_text","headings","sections","image_count","loaded_image_count","failed_image_count","pending_image_count","geometrically_visible_image_count","http_status","emulation_profile"))
    out["failed_image_records"]=[pick(x,("alt","src","rendered","naturalWidth","naturalHeight","load_status","complete","geometrically_visible")) for x in s.get("images",[]) if x.get("load_status")=="failed"]
    out["text_blocks"]=[pick(x,("text","tag","box","fontSize","fontFamily","fontWeight","lineHeight","letterSpacing","textTransform","color","effectiveBackground","effectiveBackgroundTrace","effectiveBackgroundStatus","textOpacity","contrastRatio","section")) for x in s.get("text_blocks",[])]
    return out

def compact_structural(s):
    return pick(s,("viewport","screen","visual_viewport","device_pixel_ratio","viewport_meta","document","headings","floating_accessibility_candidates","important_elements","accessibility_overlaps","bootstrap_resource_urls","bootstrap_markup_hints","bootstrap_dependency_evidence","bootstrap_resource_entries","http_status","failed_requests","runtime_errors","bootstrap_integrity_state","mobile_headline_clipping_candidates"))

def compact_phase1(d):
    profiles=[]
    for item in d.get("profiles",[]):
        profile=item.get("profile") or {}
        targets=item.get("interactive_targets") or []
        compact_targets=[]
        for t in targets:
            b=t.get("box") or {}
            is_mobile_profile = profile.get("form_factor") in {"mobile","tablet"}
            actual=profile.get("actual") or {}; width=float(actual.get("inner_width") or (profile.get("expected_viewport") or {}).get("width") or 0)
            height=float(actual.get("inner_height") or (profile.get("expected_viewport") or {}).get("height") or 0)
            x=float(b.get("x",0)); y=float(b.get("y",0)); w=float(b.get("width",0)); h=float(b.get("height",0))
            intersects=t.get("intersects_viewport")
            if intersects is None: intersects=bool(w>0 and h>0 and x<width and y<height and x+w>0 and y+h>0)
            if is_mobile_profile and intersects and not t.get("hitbox_at_least_44x44"):
                compact_targets.append(pick(t,("index","tag","role","text","identity","parent_chain","box","viewport_intersection","intersects_viewport","hitbox_at_least_44x44","hit_test_reachable","hit_test_status","blocked_hit_test_point_count")))
        header_targets=[t for t in targets if float((t.get("box") or {}).get("y",99999))<260]
        header_ids={t.get("index") for t in header_targets}
        overlaps=[]
        for pair in item.get("overlap_samples",[]):
            if pair.get("a") in header_ids and pair.get("b") in header_ids:
                overlaps.append(pair)
        landmarks=[pick(x,("tag","text","box")) for x in item.get("landmarks",[]) if x.get("tag") in {"HEADER","NAV","MAIN","H1","FOOTER","FORM"}]
        profiles.append({
          "profile":pick(profile,("name","form_factor","expected_viewport","actual")),
          "viewport_meta":item.get("viewport_meta"),"document":item.get("document"),
          "landmarks":landmarks,"interactive_target_count":item.get("interactive_target_count"),
          "interactive_target_inventory_total":item.get("interactive_target_inventory_total"),
          "interactive_target_sample_truncated":item.get("interactive_target_sample_truncated"),
          "touch_target_summary":item.get("touch_target_summary"),
          "viewport_intersecting_target_count":item.get("touch_target_summary",{}).get("viewport_intersecting"),
          "viewport_intersecting_below_44x44_count":item.get("touch_target_summary",{}).get("viewport_intersecting_below_44x44"),
          "offscreen_not_tested_count":item.get("touch_target_summary",{}).get("offscreen_not_tested"),
          "below_threshold_or_blocked_targets":compact_targets,
          "header_target_geometry":[pick(t,("index","tag","role","text","identity","parent_chain","box","viewport_intersection","intersects_viewport","hitbox_at_least_44x44","hit_test_reachable","blocked_hit_test_point_count")) for t in header_targets],
          "header_overlap_samples":overlaps,
          "overlap_count":item.get("overlap_count"),"close_spacing_count":item.get("close_spacing_count"),
          "measurement_status":item.get("measurement_status"),"validation":item.get("validation"),
          "independent_verification":item.get("independent_verification"),
          "diagnostic_only":item.get("diagnostic_only"),"scoring_eligibility":item.get("scoring_eligibility")})
    return pick(d,("schema_version","capture_fingerprint","captured_at","diagnostic_only","scoring_eligibility","independent_verification","status","capture_binding","scoring_boundary")) | {"profiles":profiles}

def compact_image_regions(m):
    regions=[pick(x,("view","viewport","image_index","alt","src","object_fit","rendered_box_document_px","visible_crop_px","visible_coverage_ratio","quality_measurement_eligible","natural_dimensions_px","upscale_ratio","aspect_ratio_delta","cv","limits")) for x in m.get("regions",[])]
    return pick(m,("status","mapping_diagnostics","region_count","quality_eligible_region_count","partial_region_count","minimum_visible_coverage_for_quality_metrics","site_median_sharpness_proxy","quality_review_candidates","blur_assessment","hero_placeholder_assessment","semantic_subject_analysis","limits")) | {"regions":regions}

def compact_mobile_navigation(n):
    return pick(n,("schema_version","activation_method","status","diagnostic_only","scoring_eligibility","provider_prompt_inclusion","score_aggregation_inclusion","viewport","initial_state","menu_control","expanded_state","submenu_states","navigation_depth","labels","disclosure_behavior","back_behavior","close_behavior","outcomes","screenshots","limits","replicate_id","replicate_observations","capture_fingerprint","capture_binding","ocr_dom_crosscheck"))

def build_reduced_packet(source):
    views=source.get("views") or {}; dom=source.get("browser_dom_ground_truth") or {}
    review=source.get("factor_review_packet") or {}; bridge=source.get("factor_evidence_bridge") or {}
    derived=source.get("derived_visual_signals") or {}; audit=source.get("interaction_functional_audit") or {}
    compact_review=pick(review,("schema_version","assessment","calibration_status","captured_views","design_freshness","required_human_decisions","production_scoring_changed","score_eligibility_changed"))
    compact_bridge=pick(bridge,("schema_version","hero_imagery","design_freshness","image_quality","privacy","scoring"))
    reduced={
      "schema_version":"factor-oriented-evidence-v1","candidate_id":source.get("candidate_id"),"business_name":source.get("business_name"),
      "evidence_mode":source.get("evidence_mode"),"transport_health":source.get("transport_health") or {},
      "capture_view_inventory":list(source.get("capture_view_inventory") or views.keys()),
      "views":{n:compact_view(views[n]) for n in VIEWS if n in views},
      "browser_dom_ground_truth":{n:compact_dom(dom[n]) for n in ("desktop","mobile") if n in dom},
      "ocr_structural_checks":{n:compact_structural((source.get("ocr_structural_checks") or {}).get(n) or {}) for n in ("desktop","mobile")},
      "design_freshness_evidence":source.get("design_freshness_evidence") or {},
      "mobile_layout_geometry":source.get("mobile_layout_geometry") or {},
      "phase1_layout_diagnostics":compact_phase1(source.get("phase1_layout_diagnostics") or {}),
       
      "factor_evidence":{
        "factor_review_packet":compact_review,"factor_evidence_bridge":compact_bridge,
        "derived_visual_signals":pick(derived,("hero_render","desktop_hero_heading","measured_design_style","design_freshness_evidence")),
        "interaction_functional_audit":audit},
      "navigation_quality_evidence":source.get("navigation_quality_evidence") or {},
      "value_level_evidence":build_value_refinement(source),
      "mobile_navigation_interaction":compact_mobile_navigation(source.get("mobile_navigation_interaction") or {}),
      "interpretation_rules":source.get("interpretation_rules") or [],
      "privacy":{"screenshots_sent_to_nim":False,"image_payloads_sent_to_nim":False}}
    sources={
      "hero_imagery":["factor_evidence.factor_evidence_bridge.hero_imagery","views.desktop_top/mobile_top","browser_dom_ground_truth.*.images"],
      "design_freshness":["factor_evidence.factor_review_packet.design_freshness","factor_evidence.factor_evidence_bridge.design_freshness","factor_evidence.derived_visual_signals.measured_design_style","browser_dom_ground_truth.*.headings/navs/sections"],
      "readability":["views.*.ocr_text/regional_crops","browser_dom_ground_truth.*.headings/text_blocks","ocr_structural_checks.*.important_elements"],
      "layout_mobile":["browser_dom_ground_truth.mobile.viewport/sections/navigation_inventory","navigation_quality_evidence","mobile_navigation_interaction","ocr_structural_checks.mobile"],
      "broken_images":["browser_dom_ground_truth.*.image_count/loaded_image_count/failed_image_records","factor_evidence.factor_evidence_bridge.image_quality"],
      "image_quality":["factor_evidence.factor_evidence_bridge.image_quality","factor_evidence.factor_review_packet.required_human_decisions.image_quality"],
      "interactions":["factor_evidence.interaction_functional_audit.outcome_classification","factor_evidence.interaction_functional_audit.viewports"]}
    present={
      "hero_imagery":bool(review.get("hero_visual_evidence") and bridge.get("hero_imagery")),
      "design_freshness":bool(review.get("design_freshness") and dom.get("desktop") and dom.get("mobile")),
      "readability":bool(views and dom and source.get("ocr_structural_checks")),
      "layout_mobile":bool(dom.get("mobile") and source.get("navigation_quality_evidence") and source.get("mobile_navigation_interaction")),
      "broken_images":bool(dom and bridge.get("image_quality")),
      "image_quality":bool(review.get("image_quality") and bridge.get("image_quality")),
      "interactions":bool(audit.get("outcome_classification") and audit.get("viewports"))}
    retained_policy={
      "views":["view","dimensions_px","ocr_text","regional_ocr_text","ocr_word_count","ocr_mean_confidence","typography","pixel_metrics","limits","regional_crops[].crop_id/bounds_px/ocr_text/ocr_word_count/ocr_mean_confidence/viewport_px/parent_view"],
      "browser_dom_ground_truth":["title","url","viewport","layout_viewport","visual_viewport","device_pixel_ratio","document","body_background","footer_text","headings","sections","image_count","loaded_image_count","failed_image_count","pending_image_count","geometrically_visible_image_count","http_status","emulation_profile","failed_image_records","text_blocks"],
      "ocr_structural_checks":["viewport","screen","visual_viewport","device_pixel_ratio","viewport_meta","document","headings","floating_accessibility_candidates","important_elements","accessibility_overlaps","bootstrap_resource_urls","bootstrap_markup_hints","bootstrap_dependency_evidence","bootstrap_resource_entries","http_status","failed_requests","runtime_errors","bootstrap_integrity_state","mobile_headline_clipping_candidates"],
      "phase1_layout_diagnostics":["capture binding and scoring-boundary metadata; viewport profile geometry; touch-target summaries; below-threshold/blocked mobile targets; header target geometry and overlaps; named landmarks"],
      "factor_evidence_bridge":["schema_version","hero_imagery","design_freshness","image_quality","privacy","scoring"],
      "factor_review_packet":["schema_version","assessment","calibration_status","captured_views","design_freshness","required_human_decisions","production_scoring_changed","score_eligibility_changed"],
      "interaction_functional_audit":["complete source audit retained once under factor_evidence"],
      "navigation_and_transport":["navigation_quality_evidence","mobile_navigation_interaction","transport_health"],
      "local_only":["capture_metadata (full browser capture manifest retained in original capture/audit artifact)"]
    }
    omitted_policy={
      "views":["ocr_words and ocr_pass_observations (redundant OCR token-level representations; retained OCR text and word counts)","regional_crops[].ocr_words (redundant token-level crop representation; retained crop OCR text)"],
      "browser_dom_ground_truth":["links (navigation inventory is retained separately)","full image records except failed-image records (retained aggregate counts and failed-image details)","raw navigation inventories when navigation_quality_evidence is present"],
      "phase1_layout_diagnostics":["full interactive-target inventories and non-header overlap samples (retained compact target summaries and relevant mobile/header geometry)"],
      "factor_evidence_bridge":["interactions duplicate (interaction_functional_audit is retained as the authoritative interaction evidence)","hero_visual_evidence/image_quality duplicate review summaries when authoritative bridge data is present"],
      "derived_visual_signals":["non-factor diagnostic measurements not mapped to production cue evidence"],
      "capture_metadata":["capture_metadata omitted from NIM prompt; full manifest retained in original capture and raw audit artifacts"]
    }
    audit_out={"schema_version":"evidence-reduction-audit-v1","experiment_type":"offline_factor_oriented_prompt_projection",
      "retained_field_policy":retained_policy,"omitted_field_policy":omitted_policy,
      "source_packet_sha256":hashlib.sha256(json.dumps(source,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
      "source_top_level_fields":sorted(source),"retained_view_count":len(reduced["views"]),"expected_view_count":len(VIEWS),
      "required_factors":list(REQUIRED),"optional_factors":list(OPTIONAL),"factor_evidence_presence":present,
      "factor_source_map":sources,"all_required_factor_sections_present":all(present[x] for x in REQUIRED),
      "no_scoring_or_evaluation_performed":True,"nim_requests_made":0,"image_payloads_sent":False,
      "known_limitations":["Structural source coverage is not proof that every cue can be decided.","No NIM assessment, evaluator execution, severity, or score comparison was performed.","Experimental projection only; not production evidence."]}
    return reduced,audit_out

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True,type=Path); p.add_argument("--output-dir",required=True,type=Path); a=p.parse_args()
    src=json.loads(a.input.read_text(encoding="utf-8")); reduced,audit=build_reduced_packet(src); a.output_dir.mkdir(parents=True,exist_ok=True)
    out=a.output_dir/"factor-oriented-evidence-packet.json"; audit_path=a.output_dir/"evidence-reduction-audit.json"
    out.write_text(json.dumps(reduced,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    audit.update({"source_bytes":a.input.stat().st_size,"reduced_bytes":out.stat().st_size,"reduction_percent":round(100*(1-out.stat().st_size/max(1,a.input.stat().st_size)),2)})
    audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"event":"offline_evidence_reduction_complete",**audit},ensure_ascii=False))
    return 0 if audit["all_required_factor_sections_present"] and audit["retained_view_count"]==len(VIEWS) else 2
if __name__=="__main__": raise SystemExit(main())
