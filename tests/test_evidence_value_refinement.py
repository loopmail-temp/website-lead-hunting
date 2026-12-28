import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"tools"))
from evidence_value_refinement import build_value_refinement

class ValueRefinementTests(unittest.TestCase):
    def test_contrast_recomputes_and_flags_equal_color_pair(self):
        source={"browser_dom_ground_truth":{"mobile":{"viewport":{"width":390,"height":844},
            "text_blocks":[
                {"text":"Readable","tag":"P","color":"rgb(0, 0, 0)","effectiveBackground":"rgb(255, 255, 255)","contrastRatio":21.0},
                {"text":"Ambiguous","tag":"A","color":"rgb(0, 0, 0)","effectiveBackground":"rgb(0, 0, 0)","contrastRatio":1.0}]}}}
        result=build_value_refinement(source)["contrast"]["mobile"]["samples"]
        self.assertEqual(result[0]["recomputed_ratio"],21.0)
        self.assertEqual(result[1]["status"],"invalid_equal_foreground_background")

    def test_targets_are_split_by_viewport_intersection(self):
        source={"phase1_layout_diagnostics":{"profiles":[{"profile":{"name":"mobile390","actual":{"inner_width":390,"inner_height":844}},
            "interactive_target_inventory_total":3,"interactive_targets":[
                {"index":0,"tag":"A","box":{"x":10,"y":10,"width":30,"height":20},"hitbox_at_least_44x44":False,"hit_test_reachable":True},
                {"index":1,"tag":"A","box":{"x":10,"y":900,"width":30,"height":20},"hitbox_at_least_44x44":False,"hit_test_reachable":None},
                {"index":2,"tag":"A","box":{"x":10,"y":10,"width":50,"height":50},"hitbox_at_least_44x44":True,"hit_test_reachable":True}]}]}}
        row=build_value_refinement(source)["viewport_target_visibility"][0]
        self.assertEqual(row["viewport_intersecting_count"],2)
        self.assertEqual(row["offscreen_not_tested_count"],1)
        self.assertEqual(row["visible_below_44x44_count"],1)

    def test_overlap_without_identity_is_not_called_a_collision(self):
        source={"phase1_layout_diagnostics":{"profiles":[{"profile":{"name":"mobile390"},
            "interactive_targets":[{"index":1,"tag":"A","box":{"x":10,"y":10,"width":30,"height":20}},
                                  {"index":2,"tag":"IMG","box":{"x":10,"y":10,"width":30,"height":20}}],
            "overlap_samples":[{"a":1,"b":2,"intersection_px":{"area":600}}]}]}}
        row=build_value_refinement(source)["overlap_identity_review"][0]
        self.assertEqual(row["classification"],"identity_or_relationship_unavailable_do_not_call_collision")

    def test_hero_ocr_and_live_dom_text_are_separate_evidence(self):
        source={"factor_evidence_bridge":{"hero_imagery":{"by_viewport":{
            "desktop":{"rendered_box_px":{"x":0,"y":50,"width":1440,"height":800},
                "ocr_status":"complete","ocr_text":"SLOGAN CONTACT US","ocr_word_box_area_percent":16.1}}}},
            "browser_dom_ground_truth":{"desktop":{"headings":[{"text":"Page H1","box":{"x":10,"y":900,"width":1000,"height":40}}],
                "links":[{"tag":"A","text":"CONTACT US","box":{"x":600,"y":700,"width":170,"height":40}}]}},
            "derived_visual_signals":{"desktop_hero_heading":{"dom_heading_text":"Page H1"}}}
        row=build_value_refinement(source)["hero_text_provenance"]["desktop"]
        self.assertEqual(row["hero_ocr_status"],"complete")
        self.assertEqual(len(row["dom_text_intersecting_hero"]),1)
        self.assertEqual(row["dom_text_intersecting_hero"][0]["text"],"CONTACT US")
        self.assertTrue(row["visual_confirmation_required"])

    def test_navigation_timeouts_remain_inconclusive(self):
        source={"interaction_functional_audit":{"viewports":[{"viewport":{"name":"mobile"},
            "control_inventory_count":10,"same_origin_click_tests":[
                {"name":"Home","status":"click_navigation_verified"},
                {"name":"Services","status":"inconclusive_timeout"}]}]}}
        row=build_value_refinement(source)["navigation_outcomes"]["viewports"][0]
        self.assertEqual(row["verified_success_count"],1)
        self.assertEqual(row["verified_failure_count"],0)
        self.assertEqual(row["inconclusive_count"],1)
        self.assertEqual(row["untested_count_lower_bound"],8)

    def test_capture_collectors_preserve_contrast_and_element_provenance(self):
        root=Path(__file__).resolve().parents[1]
        phase=(root/"tools"/"phase1_capture_diagnostics.py").read_text(encoding="utf-8")
        adapter=(root/"tools"/"nim_text_evidence_adapter.py").read_text(encoding="utf-8")
        self.assertIn("parent_chain",phase)
        self.assertIn("common_ancestor",phase)
        self.assertIn("intersects_viewport",phase)
        self.assertIn("effectiveBackgroundTrace",adapter)
        self.assertIn("solid_background_chain_composited",adapter)
        self.assertIn("scrollHeight:e.scrollHeight",adapter)

    def test_headline_two_pixel_delta_with_visible_overflow_is_not_clipping(self):
        source={"ocr_structural_checks":{"mobile":{"viewport":{"width":390,"height":844},
            "headings":[{"text":"Title","box":{"width":350,"height":48},"scrollHeight":50,"clientHeight":48,"overflow":"visible"}]}}}
        row=build_value_refinement(source)["headline_geometry"]["mobile"][0]
        self.assertEqual(row["scroll_client_delta"],2)
        self.assertEqual(row["clipping_evidence"],"not_established")

if __name__=="__main__": unittest.main()
