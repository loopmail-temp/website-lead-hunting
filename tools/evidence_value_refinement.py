#!/usr/bin/env python3
"""Offline value/provenance audit helpers. No scoring, browser actions, or NIM calls."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

RGB=re.compile(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",re.I)
def _rgb(v):
    m=RGB.fullmatch(str(v or "").strip())
    if not m:return None
    x=tuple(int(n) for n in m.groups())
    return x if all(0<=n<=255 for n in x) else None
def _lum(rgb):
    c=[n/255 for n in rgb]
    c=[n/12.92 if n<=.04045 else ((n+.055)/1.055)**2.4 for n in c]
    return .2126*c[0]+.7152*c[1]+.0722*c[2]
def _ratio(a,b):
    x,y=sorted((_lum(a),_lum(b)),reverse=True)
    return round((x+.05)/(y+.05),3)
def _intersects(b,w,h):
    if not isinstance(b,dict):return False
    x,y=float(b.get("x",0)),float(b.get("y",0))
    bw,bh=float(b.get("width",0)),float(b.get("height",0))
    return bw>0 and bh>0 and x<w and y<h and x+bw>0 and y+bh>0

def _contrast(dom):
    out={}
    for vp,s in (dom or {}).items():
        rows=[]
        for t in s.get("text_blocks",[]):
            fg,bg=_rgb(t.get("color")),_rgb(t.get("effectiveBackground"))
            if not fg or not bg:continue
            calc=_ratio(fg,bg); recorded=t.get("contrastRatio")
            rows.append({"text":str(t.get("text") or "")[:180],"tag":t.get("tag"),"box":t.get("box"),
                "viewport":s.get("viewport"),"foreground":t.get("color"),"background":t.get("effectiveBackground"),
                "background_status":t.get("effectiveBackgroundStatus","legacy_background_without_compositing_trace"),
                "background_trace":t.get("effectiveBackgroundTrace"),"recorded_ratio":recorded,
                "recomputed_ratio":calc,"ratio_delta":round(abs(float(recorded)-calc),3) if isinstance(recorded,(int,float)) else None,
                "same_foreground_background":fg==bg,
                "status":"invalid_equal_foreground_background" if fg==bg else
                    ("background_chain_composited" if t.get("effectiveBackgroundStatus")=="solid_background_chain_composited"
                     else "arithmetic_verified_background_provenance_limited")})
        out[vp]={"viewport":s.get("viewport"),"sample_count":len(rows),"samples":rows}
    return out

def _targets(phase):
    out=[]
    for item in (phase or {}).get("profiles",[]):
        p=item.get("profile") or {}; a=p.get("actual") or {}
        w=float(a.get("inner_width") or (p.get("expected_viewport") or {}).get("width") or 0)
        h=float(a.get("inner_height") or (p.get("expected_viewport") or {}).get("height") or 0)
        visible=[]; off=0
        for t in item.get("interactive_targets") or []:
            b=t.get("box") or {}
            if not _intersects(b,w,h):off+=1;continue
            visible.append({"index":t.get("index"),"tag":t.get("tag"),"text":t.get("text"),"identity":t.get("identity"),
                "parent_chain":t.get("parent_chain"),"box":b,"below_44x44":not bool(t.get("hitbox_at_least_44x44")),
                "hit_test_status":t.get("hit_test_status"),"hit_test_reachable":t.get("hit_test_reachable"),
                "blocked_hit_test_point_count":t.get("blocked_hit_test_point_count")})
        out.append({"profile":p.get("name"),"viewport":{"width":w,"height":h},
            "inventory_count":item.get("interactive_target_inventory_total"),"sampled_target_count":len(item.get("interactive_targets") or []),
            "viewport_intersecting_count":len(visible),"offscreen_not_tested_count":off,
            "visible_below_44x44_count":sum(x["below_44x44"] for x in visible),
            "visible_unreachable_count":sum(x["hit_test_reachable"] is False for x in visible),
            "visible_targets":visible,"inventory_coverage":"partial_known_limitations"})
    return out

def _overlaps(phase):
    out=[]
    for item in (phase or {}).get("profiles",[]):
        p=item.get("profile") or {}; targets={x.get("index"):x for x in item.get("interactive_targets") or []}
        for pair in item.get("overlap_samples") or []:
            a,b=targets.get(pair.get("a"),{}),targets.get(pair.get("b"),{})
            ba,bb=a.get("box") or {},b.get("box") or {}
            if max(float(ba.get("y",99999)),float(bb.get("y",99999)))>=260:continue
            out.append({"profile":p.get("name"),"a":{"index":pair.get("a"),"identity":a.get("identity"),"parent_chain":a.get("parent_chain"),"box":ba},
                "b":{"index":pair.get("b"),"identity":b.get("identity"),"parent_chain":b.get("parent_chain"),"box":bb},
                "relationship":pair.get("relationship","not_captured"),"common_ancestor":pair.get("common_ancestor"),
                "same_hit_test_tag":pair.get("same_hit_test_tag"),"intersection_px":pair.get("intersection_px"),
                "classification":"nested_or_shared_target" if pair.get("relationship") in {"a_contains_b","b_contains_a"} else
                    "shared_ancestor_overlap_requires_hit_target_review" if pair.get("relationship")=="shared_ancestor" else
                    "identity_or_relationship_unavailable_do_not_call_collision"})
    return out

def _headlines(structural):
    out={}
    for vp,s in (structural or {}).items():
        rows=[]
        for h in s.get("headings") or []:
            sh=h.get("scrollHeight",h.get("scrollHeight_px")); ch=h.get("clientHeight",h.get("clientHeight_px"))
            delta=int(sh)-int(ch) if isinstance(sh,(int,float)) and isinstance(ch,(int,float)) else None
            rows.append({"text":str(h.get("text") or "")[:180],"box":h.get("box"),"viewport":s.get("viewport"),
                "scroll_height":sh,"client_height":ch,"scroll_client_delta":delta,"overflow":h.get("overflow"),
                "clipping_evidence":"not_established" if h.get("overflow")=="visible" or delta is None or delta<=2 else "visual_confirmation_required"})
        out[vp]=rows
    return out

def _navigation(audit):
    views=[]
    for v in (audit or {}).get("viewports",[]):
        tests=v.get("same_origin_click_tests") or []; counts={}
        for t in tests:
            status=t.get("status") or "missing_status";counts[status]=counts.get(status,0)+1
        views.append({"viewport":v.get("viewport"),"inventory_count":v.get("control_inventory_count"),
            "tested_click_count":len(tests),"status_counts":counts,
            "verified_success_count":counts.get("click_navigation_verified",0),
            "verified_failure_count":counts.get("click_did_not_reach_expected_destination",0),
            "inconclusive_count":sum(n for k,n in counts.items() if k.startswith("inconclusive")),
            "untested_count_lower_bound":max(0,int(v.get("control_inventory_count") or 0)-len(tests)),
            "tests":[{"name":t.get("name"),"expected_url":t.get("href"),"actual_url":t.get("actual_url"),
                "status":t.get("status"),"attempt_count":t.get("attempt_count"),"attempt_history":t.get("attempt_history")} for t in tests]})
    return {"viewports":views,"rule":"Timeouts and untested controls are inconclusive; only explicit verified success/failure statuses are conclusive."}

def _hero_text(source):
    bridge=(source.get("factor_evidence_bridge") or {}).get("hero_imagery") or {}
    derived=source.get("derived_visual_signals") or {}
    dom=source.get("browser_dom_ground_truth") or {}
    out={}
    for vp in ("desktop","mobile"):
        hero=(bridge.get("by_viewport") or {}).get(vp) or {}
        box=hero.get("rendered_box_px") or {}
        x,y,w,h=(float(box.get(k,0)) for k in ("x","y","width","height"))
        candidates=[]; seen=set()
        snap=dom.get(vp) or {}
        for group in ("headings","text_blocks","links"):
            for item in snap.get(group) or []:
                b=item.get("box") or {}
                bx,by,bw,bh=(float(b.get(k,0)) for k in ("x","y","width","height"))
                if bw>0 and bh>0 and bx<x+w and by<y+h and bx+bw>x and by+bh>y:
                    key=(str(item.get("tag")),str(item.get("text") or ""),bx,by,bw,bh)
                    if key not in seen:
                        seen.add(key)
                        candidates.append({"source":group,"tag":item.get("tag"),"text":str(item.get("text") or "")[:140],"box":b})
        out[vp]={"hero_box":box,"hero_ocr_status":hero.get("ocr_status"),
            "hero_ocr_word_box_area_percent":hero.get("ocr_word_box_area_percent"),
            "hero_ocr_text":str(hero.get("ocr_text") or "")[:1000],
            "dom_text_intersecting_hero":candidates,
            "interpretation":"Hero-crop OCR and DOM text geometry are kept separate. OCR-only headline/logo text may be baked into the image; intersecting DOM links can be live HTML overlays. OCR area percentage is not a calibrated dominance threshold.",
            "visual_confirmation_required":True}
    out["desktop_dom_heading_crosscheck"]=derived.get("desktop_hero_heading") or {}
    return out

def build_value_refinement(source):
    return {"schema_version":"value-level-evidence-refinement-v1",
        "contrast":_contrast(source.get("browser_dom_ground_truth")),
        "viewport_target_visibility":_targets(source.get("phase1_layout_diagnostics")),
        "overlap_identity_review":_overlaps(source.get("phase1_layout_diagnostics")),
        "headline_geometry":_headlines(source.get("ocr_structural_checks")),
        "hero_text_provenance":_hero_text(source),
        "navigation_outcomes":_navigation(source.get("interaction_functional_audit")),
        "scope":"offline re-projection of existing capture; no browser actions, NIM requests, scoring, or new replicate",
        "limitations":["Contrast arithmetic is recomputed, but legacy captures do not retain full compositing provenance.",
            "Element identity/ancestor relationships are only available on captures made with the updated Phase 1 collector.",
            "No new expanded mobile-menu state or screenshot was captured.",
            "Headline geometry is not a visual clipping verdict without screenshot corroboration."]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True,type=Path);p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    source=json.loads(a.input.read_text(encoding="utf-8"));result=build_value_refinement(source)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"event":"value_level_evidence_refinement_complete","profiles":len(result["viewport_target_visibility"]),
        "overlaps":len(result["overlap_identity_review"]),"nim_requests":0,"score_changes":0}))
if __name__=="__main__":main()
