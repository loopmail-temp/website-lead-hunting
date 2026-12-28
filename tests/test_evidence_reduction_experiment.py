from __future__ import annotations
import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"tools"))
from evidence_reduction_experiment import build_reduced_packet, VIEWS, REQUIRED

class EvidenceReductionTests(unittest.TestCase):
    def sample(self):
        views={n:{"view":n,"dimensions_px":[1200,800],"ocr_text":"Representative text","regional_ocr_text":"Hero footer","ocr_words":[{"text":"duplicate"}],"ocr_pass_observations":[{"text":"duplicate"}],"regional_crops":[{"crop_id":"hero","bounds_px":[0,0,1200,300],"ocr_text":"Hero","ocr_words":[{"text":"x"}]}]} for n in VIEWS}
        dom={v:{"title":"Site","url":"https://example.test","viewport":{"width":1200},"document":{"width":1200,"height":3000},"headings":[{"text":"Heading"}],"navs":[{"text":"Home"}],"navigation_inventory":[{"items":["Home"]}],"sections":[{"text":"Section"}],"text_blocks":[{"text":"Paragraph"}],"images":[{"src":"bad.jpg","load_status":"failed"}],"image_count":1,"loaded_image_count":0,"failed_image_count":1,"phase1_layout_measurements":{"diagnostic_only":True},"links":[{"text":"noise"}]} for v in ("desktop","mobile")}
        review={"schema_version":"review-v1","assessment":"evidence_only","calibration_status":{"image_quality":"not_calibrated"},"captured_views":list(VIEWS),"design_freshness":{"dimensions":{"typography":"measured"}},"required_human_decisions":{"image_quality":"review"},"hero_visual_evidence":{"duplicate":True},"image_quality":{"duplicate":True},"image_evidence_review":{"duplicate":True}}
        bridge={"schema_version":"bridge-v1","hero_imagery":{"caption":"Patio"},"image_quality":{"assets":[{"asset_id":"a1"}]},"interactions":{"duplicate":True},"privacy":{"local":True},"scoring":{"unchanged":True}}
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

    def test_offline_experiment_never_scores_or_calls_nim(self):
        _,audit=build_reduced_packet(self.sample())
        self.assertEqual(audit["nim_requests_made"],0)
        self.assertFalse(audit["image_payloads_sent"])
        self.assertTrue(audit["no_scoring_or_evaluation_performed"])

if __name__=="__main__": unittest.main()
