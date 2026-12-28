#!/usr/bin/env python3
"""Offline, score-neutral factor-oriented evidence reduction experiment."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

VIEWS = ("desktop_top","desktop_mid","desktop_lower","desktop_bottom","mobile_top","mobile_mid","mobile_lower","mobile_bottom","desktop_scroll_sequence","mobile_scroll_sequence","desktop_bottom_text_detail","mobile_bottom_text_detail")
REQUIRED = ("hero_imagery","design_freshness","readability","layout_mobile","broken_images")
OPTIONAL = ("image_quality","interactions")

def pick(obj, keys):
    return {k: obj[k] for k in keys if isinstance(obj,dict) and k in obj}

def compact_view(v):
    out=pick(v,("view","dimensions_px","ocr_text","regional_ocr_text","ocr_word_count","ocr_mean_confidence","typography","pixel_metrics"))
    crops=[pick(x,("crop_id","bounds_px","ocr_text","ocr_word_count","ocr_mean_confidence","viewport_px","parent_view")) for x in v.get("regional_crops",[])]
    if crops: out["regional_crops"]=crops
    return out

def compact_dom(s):
    out=pick(s,("title","url","viewport","layout_viewport","visual_viewport","device_pixel_ratio","document","body_text","footer_text","headings","navs","navigation_inventory","sections","image_count","loaded_image_count","failed_image_count","pending_image_count","geometrically_visible_image_count","http_status","menu_expansion_test","emulation_profile"))
    out["failed_image_records"]=[pick(x,("alt","src","rendered","naturalWidth","naturalHeight","load_status","complete","geometrically_visible")) for x in s.get("images",[]) if x.get("load_status")=="failed"]
    out["text_blocks"]=[pick(x,("text","tag","box","fontSize","fontFamily","fontWeight","lineHeight","color","effectiveBackground","contrastRatio","section","source")) for x in s.get("text_blocks",[])]
    return out

def build_reduced_packet(source):
    views=source.get("views") or {}; dom=source.get("browser_dom_ground_truth") or {}
    review=source.get("factor_review_packet") or {}; bridge=source.get("factor_evidence_bridge") or {}
    derived=source.get("derived_visual_signals") or {}; audit=source.get("interaction_functional_audit") or {}
    compact_review=pick(review,("schema_version","assessment","calibration_status","captured_views","design_freshness","required_human_decisions","production_scoring_changed","score_eligibility_changed"))
    compact_bridge=pick(bridge,("schema_version","hero_imagery","image_quality","privacy","scoring"))
    reduced={
      "schema_version":"factor-oriented-evidence-v1","candidate_id":source.get("candidate_id"),"business_name":source.get("business_name"),
      "evidence_mode":source.get("evidence_mode"),"transport_health":source.get("transport_health") or {},
      "capture_view_inventory":list(source.get("capture_view_inventory") or views.keys()),
      "views":{n:compact_view(views[n]) for n in VIEWS if n in views},
      "browser_dom_ground_truth":{n:compact_dom(dom[n]) for n in ("desktop","mobile") if n in dom},
      "ocr_structural_checks":{n:pick((source.get("ocr_structural_checks") or {}).get(n) or {},("viewport","screen","visual_viewport","device_pixel_ratio","viewport_meta","document","headings","important_elements","mobile_headline_clipping_candidates","http_status","failed_requests","runtime_errors","bootstrap_integrity_state")) for n in ("desktop","mobile")},
      "factor_evidence":{
        "factor_review_packet":compact_review,"factor_evidence_bridge":compact_bridge,
        "derived_visual_signals":pick(derived,("hero_render","desktop_hero_heading","measured_design_style","design_freshness_evidence")),
        "interaction_functional_audit":audit},
      "navigation_quality_evidence":source.get("navigation_quality_evidence") or {},
      "mobile_navigation_interaction":source.get("mobile_navigation_interaction") or {},
      "interpretation_rules":source.get("interpretation_rules") or [],
      "privacy":{"screenshots_sent_to_nim":False,"image_payloads_sent_to_nim":False}}
    sources={
      "hero_imagery":["factor_evidence.factor_evidence_bridge.hero_imagery","views.desktop_top/mobile_top","browser_dom_ground_truth.*.images"],
      "design_freshness":["factor_evidence.factor_review_packet.design_freshness","factor_evidence.derived_visual_signals.measured_design_style","browser_dom_ground_truth.*.headings/navs/sections"],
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
    audit_out={"schema_version":"evidence-reduction-audit-v1","experiment_type":"offline_packet_projection_only",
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
