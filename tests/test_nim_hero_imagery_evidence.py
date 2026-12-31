import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nim_hero_imagery_evidence as evidence
from nim_ocr_text_rubric_v1 import cue_factor_severities

class HeroEvidenceTests(unittest.TestCase):
    def test_css_background_hero_is_resolved_from_same_viewport_dom(self):
        hero = {"status": "captioned", "images": [
            {"viewport": "desktop", "kind": "css_background", "capture_status": "complete",
             "box": {"x": 0, "y": 50, "width": 1440, "height": 800}},
            {"viewport": "mobile", "kind": "css_background", "capture_status": "complete",
             "box": {"x": 0, "y": 40, "width": 390, "height": 270}},
        ]}
        dom = {
            "desktop": {"links": [
                {"tag": "INPUT", "type": "text", "box": {"x": 100, "y": 100, "width": 250, "height": 35}},
                {"tag": "INPUT", "type": "text", "box": {"x": 450, "y": 100, "width": 250, "height": 35}},
                {"tag": "INPUT", "type": "email", "box": {"x": 800, "y": 100, "width": 250, "height": 35}},
            ]},
            "mobile": {"links": []},
        }
        result = evidence.classify_image_text_obstruction(hero, dom)
        self.assertEqual(result["status"], "yes")
        self.assertEqual(result["observations"][0]["intersecting_text_entry_field_count"], 3)

    def test_css_background_hero_is_no_when_form_fields_are_below_hero(self):
        hero = {"status": "captioned", "images": [
            {"viewport": "desktop", "kind": "css_background", "capture_status": "complete",
             "box": {"x": 0, "y": 53, "width": 1440, "height": 797}},
            {"viewport": "mobile", "kind": "css_background", "capture_status": "complete",
             "box": {"x": 0, "y": 40, "width": 390, "height": 273}},
        ]}
        dom = {
            "desktop": {"links": [
                {"tag": "INPUT", "type": "text", "box": {"x": 535, "y": 4279, "width": 346, "height": 38}},
                {"tag": "INPUT", "type": "text", "box": {"x": 535, "y": 4329, "width": 346, "height": 38}},
                {"tag": "INPUT", "type": "text", "box": {"x": 535, "y": 4379, "width": 346, "height": 38}},
            ]},
            "mobile": {"links": []},
        }
        result = evidence.classify_image_text_obstruction(hero, dom)
        self.assertEqual(result["status"], "no")
        self.assertEqual(result["observations"][0]["intersecting_text_entry_field_count"], 0)

    def test_caption_and_ocr_are_text_only_and_keep_view_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = Image.new("RGB", (1440, 900), "white")
            frame.paste(Image.new("RGB", (1000, 300), "#789abc"), (220, 102))
            frame.save(root / "desktop_top.jpg")
            packet = {"browser_dom_ground_truth": {"desktop": {
                "viewport": {"width": 1440, "height": 900},
                "images": [{"alt": "Business hero", "src": "https://example.test/hero.jpg",
                    "naturalWidth": 1000, "naturalHeight": 300,
                    "rendered": {"x": 220, "y": 102, "width": 1000, "height": 300}}]}}}
            calls = []
            def captioner(image):
                calls.append(image.size)
                return "a residential house with a garage door"
            result = evidence.collect_hero_visual_evidence(root, packet, "Garage Door Service", captioner)
            self.assertEqual(result["status"], "captioned")
            self.assertEqual(result["images"][0]["area_percent"], 23.15)
            self.assertEqual(result["images"][0]["captions"][0]["caption"], "a residential house with a garage door")
            self.assertFalse(result["captioner"]["image_bytes_sent_to_nim"])
            self.assertIn("garage door", result["text_evidence"])
            self.assertTrue((root / result["images"][0]["crop_file"]).is_file())
            self.assertEqual(len(calls), 3)

    def test_mobile_hero_uses_physical_capture_scale_and_active_slide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = Image.new("RGB", (390, 844), "white")
            frame.paste(Image.new("RGB", (390, 268), "#789abc"), (0, 18))
            frame.save(root / "mobile_top.jpg")
            packet = {"browser_dom_ground_truth": {"mobile": {
                "viewport": {"width": 390, "height": 844},
                "layout_viewport": {"width": 1160, "height": 2511},
                "css_background_images": [
                    {"tag": "DIV", "className": "slideshow_bg",
                     "backgroundImage": 'url("https://example.test/slideshow_bg.png")',
                     "box": {"x": 0, "y": 53, "width": 1160, "height": 797}},
                    {"tag": "LI", "className": "cycle-slide cycle-slide-active",
                     "backgroundImage": 'url("https://example.test/slides_01.jpg")',
                     "box": {"x": 0, "y": 53, "width": 1160, "height": 797}},
                    {"tag": "DIV", "className": "below_fold",
                     "backgroundImage": 'url("https://example.test/below.jpg")',
                     "box": {"x": 0, "y": 1651, "width": 1160, "height": 1036}},
                ]}}}
            calls = []
            result = evidence.collect_hero_visual_evidence(
                root, packet, "Test Hardscape", lambda image: calls.append(image.size) or "a stone patio")
            mobile = next(x for x in result["images"] if x["viewport"] == "mobile")
            self.assertEqual(mobile["src"], "https://example.test/slides_01.jpg")
            self.assertEqual(mobile["box"], {"x": 0, "y": 18, "width": 390, "height": 268})
            self.assertEqual(mobile["capture_status"], "complete")
            self.assertEqual(mobile["rendered_crop_dimensions_px"], {"width": 390, "height": 268})
            self.assertAlmostEqual(mobile["area_percent"], 31.8, delta=1.0)
            self.assertIn((390, 268), calls)

    def test_focused_relevance_requires_exact_caption_from_canonical_collector_schema(self):
        packet = {
            "images": [
                {"viewport": "desktop", "captions": [
                    {"region": "whole", "caption": "a pool with a stone patio and stonework", "status": "complete"},
                    {"region": "left_panel", "caption": "a stone patio beside a pool", "status": "complete"},
                ]},
                {"viewport": "mobile", "captions": [
                    {"region": "whole", "caption": "an outdoor pool with a stone patio", "status": "complete"},
                ]},
            ]
        }
        self.assertTrue(evidence.has_quoted_caption_evidence(
            packet, 'The caption "a pool with a stone patio and stonework" matches the hardscape contractor services.'
        ))
        self.assertTrue(evidence.has_quoted_caption_evidence(
            packet, "an outdoor pool with a stone patio is relevant to this stonework contractor"
        ))
        self.assertFalse(evidence.has_quoted_caption_evidence(
            packet, "The images look relevant to the business."
        ))
        # Older evidence packets remain readable during transition.
        self.assertTrue(evidence.has_quoted_caption_evidence(
            {"images": [{"captions_by_region": [{"caption": "a stone patio"}]}]},
            "The caption a stone patio is relevant."
        ))

    def test_builds_assessable_hero_summary_from_desktop_mobile_local_evidence(self):
        visual = {"status": "captioned", "images": [
            {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
             "captions": [{"region": "whole", "caption": "a pool with a stone patio", "status": "complete"}]},
            {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
             "captions": [{"region": "whole", "caption": "an outdoor pool with a stone patio", "status": "complete"}]},
        ]}
        review = {"hero_imagery": {"by_viewport": {
            "desktop": {"status": "observed", "ocr_status": "complete",
                        "rendered_area_percent_of_viewport": 79.7,
                        "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                       "matched_context_terms": ["stone"]}},
            "mobile": {"status": "observed", "ocr_status": "complete",
                       "rendered_area_percent_of_viewport": 32.35,
                       "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                      "matched_context_terms": ["stone", "outdoor"]}},
        }}}
        result = evidence.build_hero_factor_assessment(visual, review)
        self.assertEqual(result["status"], "assessed")
        self.assertEqual(result["severity"], "none")
        self.assertIn("a pool with a stone patio", result["evidence"])
        self.assertIn("an outdoor pool with a stone patio", result["evidence"])

    def test_hero_assessment_abstains_without_two_viewport_context_alignment(self):
        visual = {"status": "captioned", "images": [
            {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
             "captions": [{"region": "whole", "caption": "a pool with a stone patio", "status": "complete"}]},
        ]}
        result = evidence.build_hero_factor_assessment(visual, {"hero_imagery": {"by_viewport": {}}})
        self.assertEqual(result["status"], "insufficient")

    def test_landscape_hero_uses_overlapping_panel_captions(self):
        image = Image.new("RGB", (1440, 797), "white")
        regions = evidence._caption_regions(image)
        self.assertEqual([name for name, _ in regions],
                         ["whole", "left_panel", "right_panel"])
        self.assertEqual(regions[1][1].width, int(1440 * .62))
        self.assertEqual(regions[2][1].width, 1440 - int(1440 * .38))

    def test_missing_hero_media_is_explicit_not_a_caption_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = evidence.collect_hero_visual_evidence(Path(tmp), {"browser_dom_ground_truth": {}},
                "Test business", lambda image: "unused")
            self.assertEqual(result["status"], "no_hero_media_detected")
            self.assertEqual(result["candidate_count"], 0)

    def test_broken_hero_source_is_not_captioned_as_usable_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet = {"browser_dom_ground_truth": {"desktop": {
                "viewport": {"width": 1440, "height": 900},
                "images": [{"alt": "All Pro Septic", "src": "https://example.test/missing.jpg",
                    "naturalWidth": 0, "naturalHeight": 0,
                    "rendered": {"x": 100, "y": 100, "width": 500, "height": 250}}]}}}
            result = evidence.collect_hero_visual_evidence(
                Path(tmp), packet, "Example", lambda image: "must not be called")
            self.assertEqual(result["status"], "broken_hero_media")
            self.assertEqual(result["images"][0]["capture_status"], "source_not_loaded")
            self.assertEqual(result["images"][0]["caption_status"], "not_attempted_broken_source")
            self.assertEqual(len(result["broken_hero_media"]), 1)

    def test_captioner_initialization_failure_is_staged_redacted_and_attempted_once(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (1440, 900), "white").save(root / "desktop_top.jpg")
            Image.new("RGB", (390, 844), "white").save(root / "mobile_top.jpg")
            packet = {"browser_dom_ground_truth": {
                "desktop": {"viewport": {"width": 1440, "height": 900},
                    "images": [{"src": "https://example.test/desktop.jpg", "naturalWidth": 800,
                        "naturalHeight": 300, "rendered": {"x": 100, "y": 100, "width": 800, "height": 300}}]},
                "mobile": {"viewport": {"width": 390, "height": 844},
                    "images": [{"src": "https://example.test/mobile.jpg", "naturalWidth": 390,
                        "naturalHeight": 200, "rendered": {"x": 0, "y": 40, "width": 390, "height": 200}}]},
            }}
            failure = ValueError("nvapi-abcdefghijklmnopqrstuvwxyz0123456789 at C:\\Users\\private\\cache")
            with patch.object(evidence, "LocalBlipCaptioner", side_effect=failure) as constructor:
                result = evidence.collect_hero_visual_evidence(root, packet, "Example")
            self.assertEqual(constructor.call_count, 1)
            self.assertEqual(result["status"], "captions_incomplete")
            self.assertEqual(result["captioner"]["failure"]["stage"], "captioner_initialization")
            self.assertEqual(result["captioner"]["failure"]["error_type"], "ValueError")
            self.assertNotIn("nvapi-", result["captioner"]["failure"]["message"])
            self.assertNotIn("C:\\Users", result["captioner"]["failure"]["message"])
            self.assertTrue(all(item["caption_error"] == result["captioner"]["failure"]
                                for item in result["images"]))

    def test_composition_is_no_only_for_specific_overlapping_panel_captions(self):
        packet = {"status": "captioned", "images": [{"viewport": "desktop", "captions": [
            {"region": "left_panel", "caption": "a swimming pool beside a stone patio", "status": "complete"},
            {"region": "right_panel", "caption": "a stone patio beside an outdoor swimming pool", "status": "complete"},
        ]}]}
        result = evidence.classify_hero_composition_from_captions(packet)
        self.assertEqual(result["status"], "no")
        self.assertIn("stone", result["shared_lexical_terms"])
        self.assertIn("pool", result["shared_subject_terms"])
        self.assertIn("left-panel caption", result["evidence"])

    def test_creative_stone_run108_panel_captions_resolve_shared_pool_anchor(self):
        # Exact local BLIP captions emitted by Creative Stone Run 108.
        packet = {"images": [{"viewport": "desktop", "captions": [
            {"region": "whole", "caption": "a pool with a stone patio and a stone patio with a stone patio and a stone patio with a stone", "status": "complete"},
            {"region": "left_panel", "caption": "a stone patio with a pool and a stone patio with a stone patio and a stone patio with a stone", "status": "complete"},
            {"region": "right_panel", "caption": "a home with a pool and a large house in the background", "status": "complete"},
        ]}]}
        result = evidence.classify_hero_composition_from_captions(packet)
        self.assertEqual(result["status"], "no")
        self.assertEqual(result["basis"], "paired_panel_caption_concrete_scene_anchor")
        self.assertEqual(result["shared_subject_terms"], ["pool"])
        self.assertIn("left-panel caption", result["evidence"])
        self.assertIn("right-panel caption", result["evidence"])

    def test_composition_does_not_accept_shared_adjective_as_scene_anchor(self):
        packet = {"images": [{"viewport": "desktop", "captions": [
            {"region": "left_panel", "caption": "a stone patio with a garden", "status": "complete"},
            {"region": "right_panel", "caption": "a stone wall beside a driveway", "status": "complete"},
        ]}]}
        result = evidence.classify_hero_composition_from_captions(packet)
        self.assertEqual(result["status"], "not_visible")
        self.assertNotIn("stone", result.get("shared_subject_terms", []))

    def test_composition_abstains_when_panel_captions_are_missing_or_vague(self):
        missing = {"images": [{"viewport": "desktop", "captions": [
            {"region": "whole", "caption": "a pool", "status": "complete"}]}]}
        vague = {"images": [{"viewport": "desktop", "captions": [
            {"region": "left_panel", "caption": "a nice view", "status": "complete"},
            {"region": "right_panel", "caption": "a lovely scene", "status": "complete"}]}]}
        self.assertEqual(evidence.classify_hero_composition_from_captions(missing)["status"], "not_visible")
        self.assertEqual(evidence.classify_hero_composition_from_captions(vague)["status"], "not_visible")

    def test_composition_does_not_infer_fragmentation_from_low_lexical_overlap(self):
        packet = {"images": [{"viewport": "desktop", "captions": [
            {"region": "left_panel", "caption": "a home with a garden and stone walkway", "status": "complete"},
            {"region": "right_panel", "caption": "a patio with outdoor furniture and a pool", "status": "complete"},
        ]}]}
        self.assertEqual(evidence.classify_hero_composition_from_captions(packet)["status"], "not_visible")

    def test_hero_factor_severity_uses_new_evidence_cues(self):
        base = {"no_hero_image": "no", "generic_stock_photo": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no",
                "image_text_obstruction": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no"}
        self.assertEqual(cue_factor_severities(base)[0]["hero_imagery"], "none")
        one = dict(base, hero_composition_fragmented="yes")
        self.assertEqual(cue_factor_severities(one)[0]["hero_imagery"], "minor")
        two = dict(base, hero_business_relevance_mismatch="yes")
        self.assertEqual(cue_factor_severities(two)[0]["hero_imagery"], "moderate")
        three = dict(base, hero_composition_fragmented="yes", hero_embedded_text_dominant="yes",
                     generic_stock_photo="yes")
        self.assertEqual(cue_factor_severities(three)[0]["hero_imagery"], "severe")

if __name__ == "__main__":
    unittest.main()
