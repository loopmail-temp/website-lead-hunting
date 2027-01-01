from __future__ import annotations
import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"tools"))
from evidence_reduction_experiment import build_reduced_packet, VIEWS, REQUIRED
from evidence_cue_sufficiency_audit import audit
import nim_text_evidence_adapter as adapter

class EvidenceReductionTests(unittest.TestCase):
    def sample(self):
        views={n:{"view":n,"dimensions_px":[1200,800],"ocr_text":"Representative text","regional_ocr_text":"Hero footer","ocr_words":[{"text":"duplicate"}],"ocr_pass_observations":[{"text":"duplicate"}],"regional_crops":[{"crop_id":"hero","bounds_px":[0,0,1200,300],"ocr_text":"Hero","ocr_words":[{"text":"x"}]}]} for n in VIEWS}
        dom={v:{"title":"Site","url":"https://example.test","viewport":{"width":1200},"document":{"width":1200,"height":3000},"headings":[{"text":"Heading"}],"navs":[{"text":"Home"}],"navigation_inventory":[{"items":["Home"]}],"sections":[{"text":"Section"}],"text_blocks":[{"text":"Paragraph"}],"images":[{"src":"bad.jpg","load_status":"failed"}],"image_count":1,"loaded_image_count":0,"failed_image_count":1,"phase1_layout_measurements":{"diagnostic_only":True},"links":[{"text":"noise"}]} for v in ("desktop","mobile")}
        review={"schema_version":"review-v1","assessment":"evidence_only","calibration_status":{"image_quality":"not_calibrated"},"captured_views":list(VIEWS),"design_freshness":{"dimensions":{"typography":"measured"}},"required_human_decisions":{"image_quality":"review"},"hero_visual_evidence":{"duplicate":True},"image_quality":{"duplicate":True},"image_evidence_review":{"duplicate":True}}
        bridge={"schema_version":"bridge-v1","hero_imagery":{"caption":"Patio"},"design_freshness":{"dimensions":{"contemporary_presentation_patterns":{"observations":["legacy Bootstrap 3 grid with repeated panels"]}}},"image_quality":{"assets":[{"asset_id":"a1"}]},"interactions":{"duplicate":True},"privacy":{"local":True},"scoring":{"unchanged":True}}
        audit={"outcome_classification":{"verified_success_count":1},"viewports":[{"viewport":"desktop","outcomes":[{"result":"success"}]}]}
        return {"candidate_id":"sample","business_name":"Example","views":views,"browser_dom_ground_truth":dom,"factor_review_packet":review,"factor_evidence_bridge":bridge,"interaction_functional_audit":audit,"interaction_evidence":{"duplicate":True},"navigation_quality_evidence":{"depth":3},"mobile_navigation_interaction":{"verified":True},"derived_visual_signals":{"measured_design_style":{"font":"A"},"navigation_quality_evidence":{"duplicate":True}},"ocr_structural_checks":{"desktop":{"important_elements":[]},"mobile":{"important_elements":[]}},"transport_health":{"status":"ok"},"interpretation_rules":["Do not overclaim"]}

    def test_keeps_all_views_and_required_factor_evidence(self):
        reduced,audit=build_reduced_packet(self.sample())
        self.assertEqual(set(reduced["views"]),set(VIEWS))
        self.assertTrue(audit["all_required_factor_sections_present"])
        self.assertTrue(all(audit["factor_evidence_presence"][x] for x in REQUIRED))
        self.assertTrue(audit["factor_evidence_presence"]["image_quality"])
        self.assertTrue(audit["factor_evidence_presence"]["interactions"])

    def test_discards_repeated_ocr_and_diagnostic_only_payloads(self):
        reduced,_=build_reduced_packet(self.sample())
        view=reduced["views"]["desktop_top"]
        self.assertNotIn("ocr_words",view); self.assertNotIn("ocr_pass_observations",view)
        self.assertNotIn("ocr_words",view["regional_crops"][0])
        self.assertNotIn("links",reduced["browser_dom_ground_truth"]["desktop"])
        self.assertNotIn("phase1_layout_measurements",reduced["browser_dom_ground_truth"]["mobile"])
        self.assertNotIn("interaction_evidence",reduced["factor_evidence"])
        self.assertNotIn("interactions",reduced["factor_evidence"]["factor_evidence_bridge"])
        self.assertIn("design_freshness", reduced["factor_evidence"]["factor_evidence_bridge"])

    def test_reduced_packet_retains_cue_critical_measurements(self):
        packet=self.sample()
        packet["design_freshness_evidence"]={"dimensions":{"typography":{"observations":[{"viewport":"desktop"}]}}}
        packet["mobile_layout_geometry"]={"horizontal_overflow_px":0}
        packet["phase1_layout_diagnostics"]={"profiles":[{"profile":{"name":"mobile"},"touch_target_summary":{"below_44x44":2},"interactive_targets":[{"index":1,"box":{"y":20},"hitbox_at_least_44x44":False}],"overlap_samples":[],"landmarks":[{"tag":"NAV","text":"Menu","box":{}}]}]}
        packet["ocr_structural_checks"]={"mobile":{"accessibility_overlaps":[],"floating_accessibility_candidates":[],"bootstrap_dependency_evidence":False,"bootstrap_integrity_state":"not_applicable"}}
        packet["factor_evidence_bridge"]["image_quality"]={"content_asset_evidence":[{"asset_id":"a1","review_eligible":True}],"rendered_regions":[{"view":"mobile_top","cv":{"laplacian_variance_sharpness_proxy":100}}]}
        reduced,_=build_reduced_packet(packet)
        self.assertIn("design_freshness_evidence",reduced)
        self.assertIn("mobile_layout_geometry",reduced)
        self.assertIn("phase1_layout_diagnostics",reduced)
        self.assertEqual(reduced["phase1_layout_diagnostics"]["profiles"][0]["touch_target_summary"]["below_44x44"],2)
        self.assertIn("accessibility_overlaps",reduced["ocr_structural_checks"]["mobile"])
        self.assertIn("image_quality",reduced["factor_evidence"]["factor_evidence_bridge"])
        self.assertEqual(reduced["factor_evidence"]["factor_evidence_bridge"]["image_quality"]["rendered_regions"][0]["cv"]["laplacian_variance_sharpness_proxy"],100)
        self.assertNotIn("image_region_metrics",reduced["factor_evidence"]["derived_visual_signals"])

    def test_production_cue_inventory_is_complete_and_known_gaps_are_explicit(self):
        from evidence_cue_sufficiency_audit import audit
        result = audit({}, {})
        self.assertEqual(result["cue_count"], 58)
        self.assertIn("decision readiness", result["method_limit"])
        full = {"design_freshness_evidence":{"dimensions":{}},
                "derived_visual_signals":{"measured_design_style":{}},
                "browser_dom_ground_truth":{"desktop":{"text_blocks":[]}},
                "navigation_quality_evidence":{"by_viewport":{"desktop":{}}}}
        reduced = {"design_freshness_evidence":{"dimensions":{}},
                   "factor_evidence":{"derived_visual_signals":{"measured_design_style":{}}},
                   "browser_dom_ground_truth":{"desktop":{"text_blocks":[]}},
                   "navigation_quality_evidence":{"by_viewport":{"desktop":{}}}}
        result = audit(full, reduced)
        row = next(row for row in result["cue_rows"] if row["cue_id"] == "overall_visual_age_desktop")
        self.assertEqual(row["status"], "source_packet_insufficient")
        result=audit({}, {})
        self.assertEqual(result["cue_count"],58)
        self.assertTrue(result["all_cues_mapped"])
        by_id={row["cue_id"]:row for row in result["cue_rows"]}
        self.assertEqual(by_id["generic_stock_photo"]["status"],"unassessable_in_both")
        self.assertEqual(by_id["mobile_menu_layout_failure"]["status"],"unassessable_in_both")
        self.assertEqual(by_id["mobile_navigation_clipped"]["status"],"unassessable_in_both")
        self.assertEqual(by_id["small_tap_targets"]["status"],"source_packet_insufficient")
        self.assertIn("interactions",result["factor_level_evidence"])

    def test_reduced_packet_embeds_value_level_provenance_review(self):
        packet=self.sample()
        packet["browser_dom_ground_truth"]["mobile"]["text_blocks"]=[
            {"text":"Hello","tag":"P","box":{"x":1,"y":1,"width":40,"height":12},
             "color":"rgb(0, 0, 0)","effectiveBackground":"rgb(255, 255, 255)","contrastRatio":21.0}]
        packet["phase1_layout_diagnostics"]={"profiles":[{"profile":{"name":"mobile390","form_factor":"mobile",
            "actual":{"inner_width":390,"inner_height":844}},
            "interactive_target_inventory_total":2,
            "interactive_targets":[
                {"index":0,"tag":"A","box":{"x":10,"y":10,"width":30,"height":20},"hitbox_at_least_44x44":False},
                {"index":1,"tag":"A","box":{"x":10,"y":900,"width":30,"height":20},"hitbox_at_least_44x44":False}],
            "overlap_samples":[]}]}
        packet["ocr_structural_checks"]={"mobile":{"viewport":{"width":390,"height":844},
            "headings":[{"text":"H1","scrollHeight":50,"clientHeight":48,"overflow":"visible"}]}}
        reduced,_=build_reduced_packet(packet)
        self.assertIn("value_level_evidence",reduced)
        self.assertEqual(reduced["value_level_evidence"]["viewport_target_visibility"][0]["viewport_intersecting_count"],1)
        self.assertEqual(reduced["value_level_evidence"]["headline_geometry"]["mobile"][0]["clipping_evidence"],"not_established")
        self.assertEqual(reduced["value_level_evidence"]["contrast"]["mobile"]["samples"][0]["recomputed_ratio"],21.0)

    def test_audit_reports_retained_and_omitted_field_policies(self):
        reduced,audit=build_reduced_packet(self.sample())
        self.assertIn("views",audit["retained_field_policy"])
        self.assertIn("ocr_words",audit["omitted_field_policy"]["views"][0])
        self.assertIn("capture_metadata",audit["omitted_field_policy"]["capture_metadata"][0])
        self.assertEqual(audit["experiment_type"],"offline_factor_oriented_prompt_projection")

    def test_production_prompt_projection_uses_reduced_packet_and_emits_cue_audit(self):
        source=self.sample()
        source["capture_metadata"]={"large_capture_detail":"local-only"}
        prepared=adapter.prepare_nim_evidence_packet(source)
        self.assertEqual(set(prepared["views"]),set(VIEWS))
        self.assertNotIn("capture_metadata",prepared)
        self.assertIn("$evidence_reduction",prepared)
        self.assertTrue(adapter.CURRENT_REDUCTION_AUDIT["all_required_factor_sections_present"])
        self.assertEqual(adapter.CURRENT_CUE_SUFFICIENCY_AUDIT["cue_count"],58)
        expected_bridge = build_reduced_packet(source)[0]["factor_evidence"]["factor_evidence_bridge"]
        self.assertEqual(prepared["factor_evidence"]["factor_evidence_bridge"], expected_bridge)
        self.assertFalse(adapter.DEDUPLICATE_NIM_EVIDENCE)

    def test_factor_bridge_atoms_are_present_in_the_exact_production_batch_prompt(self):
        import json
        from nim_batch_reference_contract import build_batch_reference_contract

        bridge_atom = {
            "path": ["factor_evidence", "factor_evidence_bridge", "design_freshness",
                     "dimensions", "contemporary_presentation_patterns"],
            "value": {"observations": ["legacy Bootstrap 3 grid with repeated panels"]},
        }
        batch = {
            "batch_index": 0, "batch_count": 1,
            "source_packet_sha256": "a" * 64,
            "max_observations": 16, "atoms": [bridge_atom],
        }
        model_batch, _, _, model_questions = build_batch_reference_contract(batch, {})
        prompt = adapter.build_evidence_batch_prompt(batch, {})
        exact_payload = json.dumps(model_batch, ensure_ascii=False, separators=(",", ":"))
        self.assertIn(exact_payload, prompt)
        self.assertIn("legacy Bootstrap 3 grid with repeated panels", prompt)
        self.assertEqual(len(model_batch["atoms"]), 1)

    def test_offline_experiment_never_scores_or_calls_nim(self):
        _,audit=build_reduced_packet(self.sample())
        self.assertEqual(audit["nim_requests_made"],0)
        self.assertFalse(audit["image_payloads_sent"])
        self.assertTrue(audit["no_scoring_or_evaluation_performed"])

if __name__=="__main__": unittest.main()
