import unittest
from pathlib import Path
from evidence_aware_scoring import apply_evidence_gates, score_replicate, REQUIRED_FACTORS, OPTIONAL_FACTORS
from readability_severity import READABILITY_CUES

class EvidenceAwareScoringTests(unittest.TestCase):
    # Regression coverage: mobile viewport scaling is not a visual-age cue.
    def factors(self):
        return {name: {"state": "assessed", "severity": "none", "evidence": "No issues found."}
                for name in (*REQUIRED_FACTORS, *OPTIONAL_FACTORS)}

    def test_functional_audit_enriches_but_does_not_overwrite_nim_interaction_severity(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        replicate["factors"]["interactions"] = {
            "state": "assessed", "severity": "minor",
            "evidence": "One isolated low-impact navigation failure."
        }
        functional = {
            "state": "uncertain", "severity": None,
            "evidence": "Observed: 3 successes, 1 verified failure, 2 inconclusive timeouts.",
            "functional_outcomes": {"verified_success_count": 3, "verified_failure_count": 1,
                                    "inconclusive_timeout_count": 2}
        }
        apply_evidence_gates([replicate], {}, functional)
        interaction = replicate["factors"]["interactions"]
        self.assertEqual(interaction["state"], "assessed")
        self.assertEqual(interaction["severity"], "minor")
        self.assertEqual(interaction["functional_evidence"]["verified_failure_count"], 1)
        self.assertIn("One isolated low-impact", interaction["evidence"])
        self.assertIn("3 successes", interaction["evidence"])

    def test_clean_design_is_uncertain_without_affirmative_calibrated_evidence(self):
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": {},
                     "cue_evidence": {}}
        apply_evidence_gates([replicate], {"measured_design_style": {"by_viewport": {}}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"],
                         "no_affirmative_modern_design_evidence")

    def test_design_prompts_explain_the_gate_requirements(self):
        root = Path(__file__).resolve().parents[1]
        rubric = (root / "tools" / "nim_ocr_text_rubric_v1.py").read_text(encoding="utf-8")
        focused = (root / "tools" / "run_website_ocr_assessment.py").read_text(encoding="utf-8")
        self.assertIn("Coherent counts, ratios, palettes, and control styles", rubric)
        self.assertIn("variable font/axes", rubric)
        self.assertIn("Area or Areas tags must identify actual page regions, not design dimensions", focused)
        self.assertIn("local_visual_review_sha256_matched=true", focused)
        self.assertIn("generic caption", focused)
        self.assertIn("If no listed pattern is directly supported", focused)

    def test_clean_design_can_pass_with_six_dimension_modern_evidence(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_typography_coherent": "yes",
            "modern_component_system_consistent": "yes",
        }
        evidence = {
            "modern_hierarchy_coherent": "Area: homepage hero; Measurement: asymmetric editorial grid, heading/body ratio 2.4 and 32px section gap.",
            "modern_typography_coherent": "Area: services section; Measurement: variable font axes, Inter 700/400, 1.5 line-height, 42px/16px hierarchy.",
            "modern_component_system_consistent": "Area: navigation and service cards; Measurement: token-driven component variants with shared interactive states, 8px radius and 16px padding.",
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_body_ratio": 2.4}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size_px": 42}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"radius_px": 8}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"overflow_px": 0}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"contrast_ratio": 7.1}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {
            "design_freshness_evidence": {"dimensions": dimensions},
            "image_informed_visual_validation": {
                "status": "paired_visual_reference_validated",
                "image_payloads_sent": True,
                "reference_id": "test-paired-visual-reference",
            },
        })
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["evidence_gate"]["basis"], "symmetric_dimension_specific_modern_evidence")

    def test_text_only_generic_modern_measurements_do_not_establish_clean_design(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_typography_coherent": "yes",
            "modern_component_system_consistent": "yes",
        }
        evidence = {
            "modern_hierarchy_coherent": (
                "yes — Area: desktop hero; Measurement: H1 37px, line-height 38px, "
                "1100px width vs body 16px/26px. Area: desktop footer; Measurement: "
                "sectioned contact, logo, areas and links with measured spacing."
            ),
            "modern_typography_coherent": (
                "yes — font families Mulish (headings) and Arial (body); sizes 37px "
                "heading vs 16px body; line-heights 38px vs 26px; desktop_top, "
                "desktop_mid and desktop_bottom."
            ),
            "modern_component_system_consistent": (
                "yes — nav links share background rgb(131,83,30), border 0, radius 0, "
                "padding 17px 18px 18px; service cards share measured styling in "
                "desktop_top and desktop_mid."
            ),
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_body_ratio": 2.4}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size_px": 42}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"radius_px": 8}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"overflow_px": 0}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"contrast_ratio": 7.1}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 6}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "no_affirmative_modern_design_evidence")
        rejected = design["evidence_gate"]["reconciliation"]["rejected_cues"]
        hierarchy = next(item for item in rejected
                         if item["cue_id"] == "modern_hierarchy_coherent")
        self.assertIn("missing_modern_visual_indicator", hierarchy["failed_requirements"])
        self.assertIn("missing_area_tag", next(item for item in rejected
                                                if item["cue_id"] == "modern_typography_coherent")["failed_requirements"])
        self.assertEqual(hierarchy["area_labels"], ["desktop hero", "desktop footer"])
        self.assertTrue(hierarchy["dimension_measurement_keys"])

    def test_clean_design_stays_uncertain_when_modern_evidence_is_too_thin(self):
        cues = {"modern_hierarchy_coherent": "yes", "modern_typography_coherent": "yes"}
        evidence = {
            "modern_hierarchy_coherent": "Area: hero; Measurement: heading/body ratio 2.4.",
            "modern_typography_coherent": "Area: hero; Measurement: Inter 700/400.",
        }
        dimensions = {str(i): {"status": "evidence_available"} for i in range(6)}
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        self.assertEqual(replicate["factors"]["design_freshness"]["state"], "uncertain")

    def test_modern_design_yes_requires_area_and_measurement_tags(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_typography_coherent": "yes",
            "modern_component_system_consistent": "yes",
        }
        evidence = {key: "Looks current and professional." for key in cues}
        dimensions = {str(i): {"status": "evidence_available"} for i in range(6)}
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        self.assertEqual(replicate["factors"]["design_freshness"]["state"], "uncertain")
    def test_plural_areas_tag_is_parsed_for_dated_design_evidence(self):
        cues = {"dated_graphics_desktop": "yes"}
        evidence = {
            "dated_graphics_desktop": (
                "An ornamental illustrated logo is visible. "
                "Areas: header/navigation, hero; "
                "Measurement: crop 134x125px, ornamented illustration confirmed."
            )
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_count": 8}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 12, "local_visual_review_sha256_matched": True}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["dated_status"], "sufficient")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["dated_named_areas"],
                         ["header_navigation", "hero"])

    def test_illustrated_logo_requires_hash_matched_exact_crop_review(self):
        cues = {"dated_graphics_desktop": "yes"}
        evidence = {
            "dated_graphics_desktop": (
                "Ornamental illustrated logo visible. Area: desktop brand/logo; "
                "Measurement: exact crop 134x125px; local visual review: no hash-matched review."
            )
        }
        dimensions = {
            "component_consistency": {"status": "evidence_available", "observations": [{
                "measurements": {"control_count": 12, "local_visual_review_sha256_matched": False}
            }]},
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_count": 8}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "dated_design_claim_not_grounded")
        rejected = design["evidence_gate"]["reconciliation"]["rejected_cues"][0]
        self.assertIn("missing_dated_visual_indicator", rejected["failed_requirements"])

    def test_illustrated_logo_passes_only_with_hash_matched_exact_crop_review(self):
        cues = {"dated_graphics_desktop": "yes"}
        evidence = {
            "dated_graphics_desktop": (
                "Hash-matched local visual review confirms an ornamental illustrated logo. "
                "Area: desktop brand/logo; Measurement: exact crop 134x125px; "
                "ornamental illustrated logo confirmed by exact-crop review."
            )
        }
        dimensions = {
            "component_consistency": {"status": "evidence_available", "observations": [{
                "measurements": {"control_count": 12, "local_visual_review_sha256_matched": True}
            }]},
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_count": 8}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["dated_status"], "sufficient")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["dated_named_areas"], ["header_navigation"])

    def test_design_dimension_is_not_accepted_as_a_named_page_area(self):
        cues = {"dated_graphics_desktop": "yes"}
        evidence = {
            "dated_graphics_desktop": (
                "Ornamental illustrated logo visible. Area: typography; Measurement: exact crop 134x125px."
            )
        }
        dimensions = {
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 12, "local_visual_review_sha256_matched": True}}]},
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_count": 8}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        rejected = replicate["factors"]["design_freshness"]["evidence_gate"]["reconciliation"]["rejected_cues"][0]
        self.assertIn("unrecognized_named_area", rejected["failed_requirements"])

    def test_clean_hero_requires_current_run_desktop_mobile_caption_ocr_and_context(self):
        desktop_caption = "a pool with a stone patio and stonework"
        mobile_caption = "an outdoor pool with a stone patio"
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {"no_hero_image": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no", "image_text_obstruction": "no",
                "generic_stock_photo": "not_visible"},
            "cue_evidence": {"hero_business_relevance_mismatch":
                f'Desktop caption: "{desktop_caption}"; Mobile caption: "{mobile_caption}".'},
        }
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 79.7,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete",
                           "rendered_area_percent_of_viewport": 32.35,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["stone", "outdoor"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "assessed")
        self.assertEqual(hero["severity"], "none")
        self.assertEqual(hero["evidence_gate"]["status"], "passed")
        self.assertEqual(hero["evidence_gate"]["basis"],
                         "current_run_desktop_mobile_caption_ocr_dom_context")

    def test_clean_hero_accepts_panel_caption_rationale_with_structured_whole_view_evidence(self):
        desktop_caption = "a pool with a stone patio and a stone patio with a stone patio"
        mobile_caption = "an outdoor pool with a stone patio"
        left_caption = "a stone patio with a pool and patio furniture"
        right_caption = "a home with a pool and landscaping services banner"
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {
                "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no",
                "image_text_obstruction": "no", "generic_stock_photo": "not_visible",
            },
            # This mirrors the production NIM response: it cites the desktop
            # panel captions but does not redundantly repeat whole-image captions.
            "cue_evidence": {"hero_business_relevance_mismatch":
                f'Desktop left_panel caption: "{left_caption}"; right_panel caption: "{right_caption}". '
                "Both describe a cohesive stone patio/pool scene relevant to hardscape services."},
        }
        replicate["factors"]["hero_imagery"] = {
            "state": "uncertain", "severity": None, "evidence": "NIM abstained."
        }
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [
                     {"region": "whole", "caption": desktop_caption, "status": "complete"},
                     {"region": "left_panel", "caption": left_caption, "status": "complete"},
                     {"region": "right_panel", "caption": right_caption, "status": "complete"},
                 ]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 79.7,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete",
                           "rendered_area_percent_of_viewport": 32.35,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["outdoor", "stone"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "assessed")
        self.assertEqual(hero["severity"], "none")
        self.assertEqual(hero["evidence_gate"]["status"], "passed")
        refs = replicate["hero_evidence_validation"]["rationale_caption_refs"]
        self.assertEqual({item["region"] for item in refs}, {"left_panel", "right_panel"})

    def test_clean_hero_still_requires_a_caption_linked_relevance_rationale(self):
        desktop_caption = "a pool with a stone patio"
        mobile_caption = "an outdoor pool with a stone patio"
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {
                "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no", "image_text_obstruction": "no",
            },
            "cue_evidence": {"hero_business_relevance_mismatch": "The hero looks relevant to this business."},
        }
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete", "rendered_area_percent_of_viewport": 70,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete", "rendered_area_percent_of_viewport": 30,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["stone"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "uncertain")
        self.assertEqual(replicate["hero_evidence_validation"]["reason"],
                         "hero_relevance_note_not_linked_to_local_caption")
        self.assertEqual(hero["evidence_gate"]["reason"],
                         "hero_imagery_current_run_evidence_incomplete")

    def test_clean_hero_bridge_promotes_uncertain_factor_when_required_cues_pass(self):
        # NIM may abstain on the aggregate factor even though the deterministic
        # current-run evidence and every observable cue are complete.
        desktop_caption = "a stone patio and pool"
        mobile_caption = "an outdoor stone patio and pool"
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {
                "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no",
                "image_text_obstruction": "no", "generic_stock_photo": "not_visible",
            },
            "cue_evidence": {"hero_business_relevance_mismatch":
                f'Desktop caption: "{desktop_caption}"; Mobile caption: "{mobile_caption}".'},
        }
        replicate["factors"]["hero_imagery"] = {
            "state": "uncertain", "severity": None, "evidence": "NIM abstained."
        }
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 70,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete",
                           "rendered_area_percent_of_viewport": 30,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["outdoor", "stone"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "assessed")
        self.assertEqual(hero["severity"], "none")
        self.assertEqual(hero["evidence_gate"]["status"], "passed")
        self.assertEqual(hero["evidence_gate"]["basis"],
                         "current_run_desktop_mobile_caption_ocr_dom_context")
        self.assertEqual(replicate["cue_answers"]["generic_stock_photo"], "not_visible")

    def test_hero_bridge_preserves_abstention_for_unresolved_observable_cue(self):
        desktop_caption = "a stone patio and pool"
        mobile_caption = "an outdoor stone patio and pool"
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {
                "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
                "hero_composition_fragmented": "not_visible", "hero_embedded_text_dominant": "no",
                "hero_promo_overlay": "no", "dated_nav_buttons": "no",
                "image_text_obstruction": "no",
            },
            "cue_evidence": {"hero_business_relevance_mismatch":
                f'Desktop caption: "{desktop_caption}"; Mobile caption: "{mobile_caption}".'},
        }
        replicate["factors"]["hero_imagery"] = {"state": "uncertain", "severity": None}
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 70,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete",
                           "rendered_area_percent_of_viewport": 30,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["stone"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "uncertain")
        self.assertEqual(hero["evidence_gate"]["status"], "blocked")
        self.assertEqual(hero["evidence_gate"]["reason"],
                         "hero_imagery_current_run_evidence_incomplete")

    def test_clean_hero_stays_uncertain_when_mobile_evidence_is_missing(self):
        replicate = {
            "replicate": 1, "factors": self.factors(),
            "cue_answers": {"no_hero_image": "no", "hero_business_relevance_mismatch": "no"},
            "cue_evidence": {"hero_business_relevance_mismatch": 'Desktop caption: "a stone patio".'},
        }
        signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": "a stone patio", "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 50,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
            }}},
        }
        apply_evidence_gates([replicate], signals)
        hero = replicate["factors"]["hero_imagery"]
        self.assertEqual(hero["state"], "uncertain")
        self.assertEqual(hero["evidence_gate"]["reason"],
                         "hero_imagery_current_run_evidence_incomplete")

    def test_generic_clean_label_without_evidence_becomes_uncertain(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        replicate["factors"]["readability"]["evidence"] = "Evidence packet contained no positive cue."
        apply_evidence_gates([replicate], {})
        self.assertEqual(replicate["factors"]["readability"]["state"], "uncertain")
        self.assertEqual(replicate["factors"]["readability"]["evidence_gate"]["reason"],
                         "clean_result_without_cue_level_evidence")

    def test_image_quality_proxy_metrics_do_not_establish_quality(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        apply_evidence_gates([replicate], {"image_region_metrics": {
            "semantic_subject_analysis": "not_available_in_text_only_pipeline"}})
        quality = replicate["factors"]["image_quality"]
        self.assertEqual(quality["state"], "uncertain")
        self.assertEqual(quality["evidence_gate"]["reason"], "image_quality_not_calibrated")

    def test_mobile_scaling_alone_cannot_become_design_freshness_age(self):
        replicate = {
            "replicate": 1,
            "factors": self.factors(),
            "cue_answers": {
                "modern_layout_responsive": "no",
                "legacy_typography_branding_desktop": "no",
                "legacy_navigation_controls_desktop": "no",
                "legacy_section_presentation_desktop": "no",
                "legacy_color_surface_desktop": "no",
                "visual_inconsistency_desktop": "no",
            },
            "cue_evidence": {},
        }
        replicate["factors"]["design_freshness"]["severity"] = "minor"
        apply_evidence_gates([replicate], {})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertIsNone(design["severity"])
        self.assertEqual(design["evidence_gate"]["reason"],
                         "mobile_responsiveness_is_not_design_age")

    def test_positive_design_cue_requires_its_own_evidence(self):
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": {"legacy_navigation_controls_desktop": "yes"},
                     "cue_evidence": {}}
        replicate["factors"]["design_freshness"]["severity"] = "minor"
        apply_evidence_gates([replicate], {})
        self.assertEqual(replicate["factors"]["design_freshness"]["state"], "uncertain")

    def test_score_is_withheld_when_any_required_factor_is_unassessed(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        replicate["factors"]["interactions"]["state"] = "not_applicable"
        replicate["factors"]["interactions"]["severity"] = None
        apply_evidence_gates([replicate], {})
        result = score_replicate(replicate,
            {"hero_imagery":50,"image_quality":50,"design_freshness":60,"readability":50,
             "layout_mobile":50,"broken_images":50,"interactions":10},
            {"none":0,"minor":5,"moderate":25,"severe":50},
            {"none":0,"minor":5,"moderate":50,"severe":60},
            {"none":0,"minor":1,"moderate":5,"severe":10})
        self.assertIsNone(result["score"])
        self.assertEqual(result["score_status"], "withheld_insufficient_evidence")
        self.assertIsNotNone(result["partial_score"])
        self.assertIn("design_freshness", result["excluded_factors"])
        self.assertIn("image_quality", result["excluded_factors"])
        self.assertIn("interactions", result["excluded_factors"])

    def test_interaction_not_applicable_requires_explicit_empty_dom_inventory(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        interaction = {"state": "not_applicable", "severity": None,
                       "not_applicable_eligible": False,
                       "functional_behavior_tested": False}
        apply_evidence_gates([replicate], {}, interaction)
        self.assertEqual(replicate["factors"]["interactions"]["state"], "uncertain")
        self.assertEqual(replicate["factors"]["interactions"]["evidence_gate"]["reason"],
                         "interaction_not_applicable_without_empty_control_inventory")

    def test_empty_control_inventory_allows_interaction_not_applicable(self):
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": {key: "no" for key in READABILITY_CUES},
                     "cue_evidence": {key: "The corresponding visible text/viewport check was inspected; no defect observed."
                                      for key in READABILITY_CUES}}
        for name in ("hero_imagery", "layout_mobile"):
            replicate["factors"][name]["evidence"] = "Inspected visible hero/layout evidence at desktop and mobile; no material issue observed."
        replicate["factors"]["image_quality"]["evidence"] = "Inspected all eligible content assets with complete current-run measurements; no technical rendering defect observed."
        replicate["factors"]["readability"]["evidence"] = "Inspected primary text, navigation, service and contact areas at desktop and mobile; no material readability issue observed."
        interaction = {"state": "not_applicable", "severity": None,
                       "not_applicable_eligible": True,
                       "functional_behavior_tested": False}
        replicate["cue_answers"].update({
            "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
            "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
            "hero_promo_overlay": "no", "dated_nav_buttons": "no",
            "image_text_obstruction": "no",
        })
        desktop_caption = "a pool with a stone patio"
        mobile_caption = "an outdoor pool with a stone patio"
        replicate["cue_evidence"]["hero_business_relevance_mismatch"] = (
            f'Desktop caption: "{desktop_caption}"; Mobile caption: "{mobile_caption}".')
        calibrated_signals = {
            "hero_visual_evidence": {"status": "captioned", "images": [
                {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
                {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
                 "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
            ]},
            "image_evidence_review": {"hero_imagery": {"by_viewport": {
                "desktop": {"status": "observed", "ocr_status": "complete",
                            "rendered_area_percent_of_viewport": 60,
                            "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                           "matched_context_terms": ["stone"]}},
                "mobile": {"status": "observed", "ocr_status": "complete",
                           "rendered_area_percent_of_viewport": 30,
                           "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                          "matched_context_terms": ["stone", "outdoor"]}},
            }}},
            "image_region_metrics": {"quality_validation": {"status": "calibrated"}},
            "measured_design_style": {
                "calibration": {"status": "validated"},
                "affirmative_modern_evidence": {"status": "sufficient"},
            },
            "image_informed_visual_validation": {
                "status": "validated", "image_payloads_sent": True,
                "reference_id": "paired-reference-test",
            },
        }
        apply_evidence_gates([replicate], calibrated_signals, interaction)
        self.assertEqual(replicate["factors"]["hero_imagery"]["state"], "assessed")
        self.assertIn("interactions", replicate["evidence_coverage"]["not_applicable_factors"])

    def test_complete_inventory_with_no_content_images_can_assess_image_quality_cleanly(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        replicate["factors"]["image_quality"]["evidence"] = "Evidence packet contained no positive cue."
        signals = {"factor_evidence_bridge": {"image_quality": {
            "asset_count": 2, "asset_candidate_count": 2,
            "asset_duplicate_content_count": 0, "asset_terminal_missing_count": 0,
            "asset_unresolved_retrieval_error_count": 0,
            "review_eligible_asset_count": 0, "excluded_asset_count": 2,
            "asset_retrieval_error_count": 0,
            "eligibility_reconciliation": {"status": "reconciled"},
        }}}
        apply_evidence_gates([replicate], signals)
        quality = replicate["factors"]["image_quality"]
        self.assertEqual(quality["state"], "assessed")
        self.assertEqual(quality["severity"], "none")
        self.assertEqual(quality["evidence_gate"]["basis"], "complete_inventory_no_eligible_content_images")
        self.assertIn("hero presence", quality["evidence"])


    def test_confirmed_404_sources_can_complete_no_content_image_inventory(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        signals = {"factor_evidence_bridge": {"image_quality": {
            "asset_count": 1, "asset_candidate_count": 4,
            "asset_duplicate_content_count": 1, "asset_terminal_missing_count": 2,
            "asset_unresolved_retrieval_error_count": 0,
            "review_eligible_asset_count": 0, "excluded_asset_count": 1,
            "asset_retrieval_error_count": 2,
            "eligibility_reconciliation": {"status": "reconciled"},
        }}}
        apply_evidence_gates([replicate], signals)
        quality = replicate["factors"]["image_quality"]
        self.assertEqual(quality["state"], "assessed")
        self.assertEqual(quality["severity"], "none")
        self.assertEqual(quality["evidence_gate"]["basis"],
                         "complete_inventory_no_eligible_content_images")
        self.assertIn("confirmed HTTP 404 sources", quality["evidence"])

    def test_unresolved_image_retrieval_errors_still_block_clean_inventory(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        signals = {"factor_evidence_bridge": {"image_quality": {
            "asset_count": 1, "asset_candidate_count": 4,
            "asset_duplicate_content_count": 1, "asset_terminal_missing_count": 1,
            "asset_unresolved_retrieval_error_count": 1,
            "review_eligible_asset_count": 0, "excluded_asset_count": 1,
            "asset_retrieval_error_count": 2,
            "eligibility_reconciliation": {"status": "reconciled"},
        }}}
        apply_evidence_gates([replicate], signals)
        quality = replicate["factors"]["image_quality"]
        self.assertEqual(quality["state"], "uncertain")
        self.assertEqual(quality["evidence_gate"]["reason"], "image_quality_not_calibrated")

    def test_clean_interaction_sample_is_reconciled_consistently_when_nim_omits_factor(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        replicate["factors"]["interactions"] = {"state": "uncertain", "severity": None}
        interaction = {
            "state": "uncertain", "severity": None,
            "functional_outcomes": {
                "tested_outcome_count": 16, "verified_success_count": 16,
                "verified_failure_count": 0, "inconclusive_timeout_count": 0,
                "inconclusive_count": 0,
            },
            "evidence": "16 successful safe browser clicks; untested controls remain unverified.",
        }
        apply_evidence_gates([replicate], {}, interaction)
        result = replicate["factors"]["interactions"]
        self.assertEqual(result["state"], "assessed")
        self.assertEqual(result["severity"], "none")
        self.assertTrue(result["functional_behavior_tested"])
        self.assertTrue(result["evidence_gate"]["untested_controls_remain_unverified"])

    def test_interaction_sample_below_minimum_or_with_inconclusive_outcomes_stays_uncertain(self):
        replicate = {"replicate": 1, "factors": self.factors()}
        interaction = {
            "state": "uncertain", "severity": None,
            "functional_outcomes": {
                "tested_outcome_count": 4, "verified_success_count": 4,
                "verified_failure_count": 0, "inconclusive_timeout_count": 0,
                "inconclusive_count": 0,
            },
        }
        apply_evidence_gates([replicate], {}, interaction)
        self.assertEqual(replicate["factors"]["interactions"]["state"], "uncertain")

    def test_descriptive_area_labels_and_generic_metrics_do_not_prove_modernity(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_component_system_consistent": "yes",
            "modern_presentation_coherent": "yes",
        }
        evidence = {
            "modern_hierarchy_coherent": "Area: desktop content; Measurement: H1 22px and body 16px with a 1.375 ratio.",
            "modern_component_system_consistent": "Area: desktop controls; Measurement: 27 controls, 4 navigation links, 15px padding, consistent flat styling.",
            "modern_presentation_coherent": "Area: desktop sections; Measurement: 5 semantic sections with 20px padding and repeated geometry.",
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"ratio": 1.375}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"controls": 27}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"sections": 5}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size": 16}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "no_affirmative_modern_design_evidence")
        self.assertTrue(all(item["reason"] == "missing_modern_visual_indicator"
                            for item in design["evidence_gate"]["reconciliation"]["rejected_cues"]))


    def test_creative_stone_run113_generic_modern_measurements_do_not_clear_design(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_typography_coherent": "yes",
            "modern_component_system_consistent": "yes",
            "modern_color_system_coherent": "yes",
            "modern_presentation_coherent": "yes",
            "modern_layout_responsive": "no",
        }
        evidence = {
            "modern_hierarchy_coherent": "Area: desktop_top; Measurement: H1 37px vs body 16px, ratio 2.31. Area: mobile_top; Measurement: H1 22px vs body 13px, ratio 1.69.",
            "modern_typography_coherent": "Area: desktop_top; Measurement: Mulish 17px uppercase navigation, Arial 16px body, line-height 26px. Area: mobile_top; Measurement: Mulish 22px H1, Arial 13px body.",
            "modern_component_system_consistent": "Area: desktop controls; Measurement: 64 controls, 9 style signatures, 39.1% common share, radius 0px. Area: mobile controls; Measurement: 49 controls, 6 style signatures.",
            "modern_color_system_coherent": "Area: desktop content; Measurement: 135 color samples, 10 distinct values, consistent palette. Area: mobile content; Measurement: 115 samples, 7 distinct values.",
            "modern_presentation_coherent": "Area: desktop sections; Measurement: 8 semantic sections, 26 rendered images. Area: mobile sections; Measurement: 8 semantic sections, 27 rendered images.",
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_body_ratio": 2.31}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size": 37, "line_height": 26}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 64, "style_signature_count": 9, "border_radius": 0}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 135, "distinct_color_count": 10}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 8, "image_count": 26}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440, "document_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "no_affirmative_modern_design_evidence")
        self.assertFalse(replicate["evidence_coverage"]["score_eligible"])
        self.assertEqual(
            {item["cue_id"] for item in design["evidence_gate"]["reconciliation"]["rejected_cues"]},
            set(cues) - {"modern_layout_responsive"},
        )

    def test_creative_stone_run89_weak_legacy_measurements_do_not_prove_dated_design(self):
        cues = {
            "legacy_typography_branding_desktop": "yes",
            "legacy_navigation_controls_desktop": "yes",
            "legacy_section_presentation_desktop": "yes",
            "legacy_color_surface_desktop": "yes",
        }
        evidence = {
            "legacy_typography_branding_desktop": "Area: main heading; Measurement: H1 37px, line-height 38px, uppercase. Area: hero slideshow; Measurement: OCR branding text.",
            "legacy_navigation_controls_desktop": "Area: top navigation; Measurement: 7 uppercase links, 17px font, border 0, radius 0, shadow none.",
            "legacy_section_presentation_desktop": "Area: services section; Measurement: repeated plain rectangular image cards, no measured grid/flex layout.",
            "legacy_color_surface_desktop": "Area: navigation bar; Measurement: brown background rgb(131,83,30), red body links, 10 distinct color values.",
        }
        dimensions = {
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size": 37, "line_height": 38}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 7, "border_radius": 0}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 7, "image_count": 4}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 135, "distinct_color_count": 10}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "dated_design_claim_not_grounded")
        self.assertFalse(replicate["evidence_coverage"]["score_eligible"])

    def test_factor_weights_remain_external_and_unchanged(self):
        self.assertEqual(len(REQUIRED_FACTORS), 5)
        from evidence_aware_scoring import OPTIONAL_FACTORS
        self.assertEqual(set(OPTIONAL_FACTORS), {"image_quality", "interactions"})

    def test_missing_optional_factors_do_not_block_required_factor_coverage(self):
        replicate = {"replicate": 1, "factors": {
            name: {"state": "assessed", "severity": "none", "evidence": f"Checked {name}"}
            for name in REQUIRED_FACTORS
        }}
        cues = {key: "no" for key in READABILITY_CUES}
        cue_evidence = {key: "Inspected the corresponding visible text and viewport; no defect observed."
                        for key in READABILITY_CUES}
        desktop_caption = "a pool with a stone patio"
        mobile_caption = "an outdoor pool with a stone patio"
        cues.update({
            "no_hero_image": "no", "hero_business_relevance_mismatch": "no",
            "hero_composition_fragmented": "no", "hero_embedded_text_dominant": "no",
            "hero_promo_overlay": "no", "dated_nav_buttons": "no",
            "image_text_obstruction": "no",
        })
        cue_evidence["hero_business_relevance_mismatch"] = (
            f'Desktop caption: "{desktop_caption}"; Mobile caption: "{mobile_caption}".')
        signals = {"hero_visual_evidence": {"status": "captioned", "images": [
            {"viewport": "desktop", "capture_status": "complete", "caption_status": "complete",
             "captions": [{"region": "whole", "caption": desktop_caption, "status": "complete"}]},
            {"viewport": "mobile", "capture_status": "complete", "caption_status": "complete",
             "captions": [{"region": "whole", "caption": mobile_caption, "status": "complete"}]},
        ]}, "image_evidence_review": {"hero_imagery": {"by_viewport": {
            "desktop": {"status": "observed", "ocr_status": "complete",
                        "rendered_area_percent_of_viewport": 60,
                        "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                       "matched_context_terms": ["stone"]}},
            "mobile": {"status": "observed", "ocr_status": "complete",
                       "rendered_area_percent_of_viewport": 30,
                       "service_relevance_evidence": {"state": "service_context_alignment_detected",
                                                      "matched_context_terms": ["stone", "outdoor"]}},
        }}}, "measured_design_style": {
            "calibration": {"status": "validated"},
            "affirmative_modern_evidence": {"status": "sufficient"},
        }, "image_informed_visual_validation": {
            "status": "validated", "image_payloads_sent": True,
            "reference_id": "paired-reference-test",
        }}
        replicate["cue_answers"] = cues
        replicate["cue_evidence"] = cue_evidence
        apply_evidence_gates([replicate], signals)
        coverage = replicate["evidence_coverage"]
        self.assertTrue(coverage["score_eligible"])
        self.assertEqual(coverage["required_factor_count"], 5)
        self.assertEqual(set(coverage["optional_unassessed_factors"]), {"image_quality", "interactions"})
        self.assertNotIn("image_quality", replicate["factors"])
        self.assertNotIn("interactions", replicate["factors"])


    def test_dated_design_requires_specific_visual_indicators_and_measurements(self):
        cues={"legacy_typography_branding_desktop":"yes", "legacy_navigation_controls_desktop":"yes", "legacy_section_presentation_desktop":"yes"}
        evidence={
        "legacy_typography_branding_desktop":"Area: header navigation; Measurement: decorative display font used for body text; 14px body type.",
        "legacy_navigation_controls_desktop":"Area: header navigation; Measurement: image-sliced navigation controls with bevel treatment; 6 controls.",
        "legacy_section_presentation_desktop":"Area: main content; Measurement: skeuomorphic presentation with beveled panel framing across 5 service panels."}
        dims={"typography":{"status":"evidence_available","observations":[{"measurements":{"font_sizes_px":[14,16],"font_families":["Decorative Display","Arial"]}}]},
        "component_consistency":{"status":"evidence_available","observations":[{"measurements":{"control_count":6,"style_signature_count":5}}]},
        "contemporary_presentation_patterns":{"status":"evidence_available","observations":[{"measurements":{"section_count":5,"panel_count":5}}]},
        "layout_conventions":{"status":"evidence_available","observations":[{"measurements":{"viewport_width":1440}}]}}
        r={"replicate":1,"factors":self.factors(),"cue_answers":cues,"cue_evidence":evidence}
        r["factors"]["design_freshness"]["severity"]="severe"
        apply_evidence_gates([r],{"design_freshness_evidence":{"dimensions":dims}})
        self.assertEqual(r["factors"]["design_freshness"]["state"],"assessed")
        self.assertEqual(r["factors"]["design_freshness"]["evidence_gate"]["basis"],"multiple_independent_strong_dated_patterns")

    def test_neutral_style_and_accessibility_measurements_do_not_establish_dated_design(self):
        cues={"legacy_typography_branding_desktop":"yes", "legacy_navigation_controls_desktop":"yes", "legacy_section_presentation_desktop":"yes", "legacy_color_surface_desktop":"yes", "visual_inconsistency_desktop":"yes"}
        evidence={
        "legacy_typography_branding_desktop":"Area: hero heading; Measurement: 37px uppercase H1, Arial body text 16px.",
        "legacy_navigation_controls_desktop":"Area: navigation; Measurement: 25 menu items, depth 3, 4 image-based controls.",
        "legacy_section_presentation_desktop":"Area: services section; Measurement: 7 repeated service cards and 4 gallery images.",
        "legacy_color_surface_desktop":"Area: navigation; Measurement: earth-tone palette rgb(131,83,30), 7 contrast failures below 4.5:1.",
        "visual_inconsistency_desktop":"Area: navigation vs footer; Measurement: contrast ratios 4.62 and 1.05; different font sizes."}
        dims={"typography":{"status":"evidence_available","observations":[{"measurements":{"font_sizes_px":[37,16],"font_families":["Arial","Mulish"]}}]},
        "component_consistency":{"status":"evidence_available","observations":[{"measurements":{"control_count":25,"style_signature_count":9}}]},
        "contemporary_presentation_patterns":{"status":"evidence_available","observations":[{"measurements":{"section_count":7,"rendered_images":4}}]},
        "color_visual_consistency":{"status":"evidence_available","observations":[{"measurements":{"color_sample_count":20,"below_4_5_count":7}}]},
        "visual_hierarchy_composition":{"status":"evidence_available","observations":[{"measurements":{"heading_body_font_size_ratio":2.3}}]}}
        r={"replicate":1,"factors":self.factors(),"cue_answers":cues,"cue_evidence":evidence}
        r["factors"]["design_freshness"]["severity"]="severe"
        apply_evidence_gates([r],{"design_freshness_evidence":{"dimensions":dims}})
        d=r["factors"]["design_freshness"]
        self.assertEqual(d["state"],"uncertain")
        self.assertEqual(d["evidence_gate"]["reason"],"dated_design_claim_not_grounded")
        rejected=d["evidence_gate"]["reconciliation"]["rejected_cues"]
        self.assertTrue(all(x["reason"]=="missing_dated_visual_indicator" for x in rejected))

    def test_palette_contrast_and_nested_navigation_are_not_dated_indicators(self):
        from evidence_aware_scoring import _dated_visual_indicator
        self.assertFalse(_dated_visual_indicator("legacy_color_surface_desktop","color_visual_consistency","Earth-tone palette with contrast ratios below 4.5:1."))
        self.assertFalse(_dated_visual_indicator("legacy_navigation_controls_mobile","component_consistency","Nested navigation depth 4, uppercase labels, and image-based menu icon."))
        self.assertTrue(_dated_visual_indicator("legacy_navigation_controls_desktop","component_consistency","Image-sliced navigation controls with beveled glossy raised treatment."))
    def test_dated_graphics_requires_named_area_measured_component_and_specific_pattern(self):
        cues = {"dated_graphics_desktop": "yes"}
        evidence = {
            "dated_graphics_desktop": (
                "Area: header navigation and service cards; Measurement: 64 measured controls "
                "across 9 style signatures; Dated visual indicator: beveled controls."
            )
        }
        dimensions = {
            "component_consistency": {"status": "evidence_available", "observations": [
                {"measurements": {"control_count": 64, "style_signature_count": 9}}
            ]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size_sample_count": 58}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 1440}}]},
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [{"measurements": {"heading_count": 1}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": cues,
                     "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["severity"], "moderate")
        self.assertEqual(design["evidence_gate"]["basis"], "single_strong_dated_pattern")

    def test_legacy_bootstrap_three_repeated_panel_grid_is_specific_dated_pattern(self):
        cues = {"legacy_section_presentation_desktop": "yes"}
        evidence = {
            "legacy_section_presentation_desktop": (
                "Area: desktop main content; Measurement: legacy Bootstrap 3 grid "
                "with repeated three-column panels; col-xs-12 col-sm-4 col-md-4."
            )
        }
        dimensions = {
            "contemporary_presentation_patterns": {"status": "evidence_available",
                "observations": [{"measurements": {"section_count": 9,
                    "content_region_proxies": 3}}]},
            "typography": {"status": "evidence_available",
                "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "component_consistency": {"status": "evidence_available",
                "observations": [{"measurements": {"control_count": 12}}]},
            "layout_conventions": {"status": "evidence_available",
                "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {
            "design_freshness_evidence": {"dimensions": dimensions}
        })
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["severity"], "moderate")
        reconciliation = design["evidence_gate"]["reconciliation"]
        self.assertEqual(reconciliation["dated_status"], "sufficient")
        self.assertIn("legacy_framework_grid", reconciliation["dated_indicator_families"])
        self.assertEqual(reconciliation["dated_supporting_dimensions"],
                         ["contemporary_presentation_patterns"])

    def test_bootstrap_version_alone_does_not_establish_dated_design(self):
        cues = {"legacy_section_presentation_desktop": "yes"}
        evidence = {
            "legacy_section_presentation_desktop": (
                "Area: desktop main content; Measurement: Bootstrap 3 is loaded; "
                "three columns are present."
            )
        }
        dimensions = {
            "contemporary_presentation_patterns": {"status": "evidence_available",
                "observations": [{"measurements": {"section_count": 9}}]},
            "typography": {"status": "evidence_available",
                "observations": [{"measurements": {"font_sizes_px": [14, 24]}}]},
            "component_consistency": {"status": "evidence_available",
                "observations": [{"measurements": {"control_count": 12}}]},
            "layout_conventions": {"status": "evidence_available",
                "observations": [{"measurements": {"viewport_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {
            "design_freshness_evidence": {"dimensions": dimensions}
        })
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["dated_status"],
                         "insufficient")

    def test_ornamental_illustrated_logo_is_a_measured_dated_graphics_pattern(self):
        cues={"dated_graphics_desktop":"yes"}
        evidence={"dated_graphics_desktop":(
            "Area: desktop brand/logo; Measurement: 508x200px local crop; OCR reads CREATIVE CARPENTRY; "
            "CV measures six RGB edge transitions on each of three frame edges and a highlight band "
            "24.8 luma points above darker adjacent bands. Dated visual indicator: ornamental illustrated logo."
        )}
        dimensions={
            "component_consistency":{"status":"evidence_available","observations":[
                {"measurements":{"control_crop_dimensions_px":{"width":508,"height":200},
                                  "local_visual_review_sha256_matched":True,
                                  "control_crop_perimeter_band_profile":{"left":{"transitions_ge_25_rgb":6}}}}
            ]},
            "typography":{"status":"evidence_available","observations":[{"measurements":{"font_size_sample_count":58}}]},
            "layout_conventions":{"status":"evidence_available","observations":[{"measurements":{"viewport_width":1440}}]},
            "visual_hierarchy_composition":{"status":"evidence_available","observations":[{"measurements":{"heading_count":1}}]},
        }
        replicate={"replicate":1,"factors":self.factors(),"cue_answers":cues,"cue_evidence":evidence}
        replicate["factors"]["design_freshness"]["severity"]="moderate"
        apply_evidence_gates([replicate],{"design_freshness_evidence":{"dimensions":dimensions}})
        design=replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"],"assessed")
        self.assertEqual(design["severity"],"moderate")
        self.assertIn("ornamental_illustrated_branding",design["evidence_gate"]["reconciliation"]["dated_indicator_families"])

    def test_dated_claim_with_wrong_dimension_measurements_is_uncertain(self):
        r={"replicate":1,"factors":self.factors(),"cue_answers":{"legacy_typography_branding_desktop":"yes"},
        "cue_evidence":{"legacy_typography_branding_desktop":"Area: header navigation; Measurement: 7 uppercase links."}}
        r["factors"]["design_freshness"]["severity"]="severe"
        dims={"typography":{"status":"evidence_available","observations":[{"measurements":{"section_count":6}}]}}
        apply_evidence_gates([r],{"design_freshness_evidence":{"dimensions":dims}})
        self.assertEqual(r["factors"]["design_freshness"]["state"],"uncertain")

    def test_contradictory_modern_and_dated_evidence_stays_uncertain(self):
        cues={"modern_typography_coherent":"yes","modern_component_system_consistent":"yes","modern_presentation_coherent":"yes",
        "legacy_typography_branding_desktop":"yes","legacy_navigation_controls_desktop":"yes","legacy_section_presentation_desktop":"yes"}
        evidence={"modern_typography_coherent":"Area: header navigation; Measurement: variable font axes; font sizes 37px and 16px.",
        "modern_component_system_consistent":"Area: service cards; Measurement: token-driven component variants with interactive states; 8px radius and 16px padding.",
        "modern_presentation_coherent":"Area: footer contact; Measurement: layered full-bleed editorial composition across 6 semantic sections with 24px spacing.",
        "legacy_typography_branding_desktop":"Area: header navigation; Measurement: decorative display font used for body text; 14px body type.",
        "legacy_navigation_controls_desktop":"Area: header navigation; Measurement: image-sliced navigation controls with beveled treatment; 7 controls.",
        "legacy_section_presentation_desktop":"Area: main content; Measurement: skeuomorphic presentation with beveled panel framing across 6 sections."}
        dims={"typography":{"status":"evidence_available","observations":[{"measurements":{"font_sizes_px":[37,16]}}]},
        "component_consistency":{"status":"evidence_available","observations":[{"measurements":{"control_count":7,"style_signature_count":5}}]},
        "contemporary_presentation_patterns":{"status":"evidence_available","observations":[{"measurements":{"section_count":6}}]},
        "visual_hierarchy_composition":{"status":"evidence_available","observations":[{"measurements":{"heading_body_font_size_ratio":2.3}}]}}
        r={"replicate":1,"factors":self.factors(),"cue_answers":cues,"cue_evidence":evidence}
        r["factors"]["design_freshness"]["severity"]="severe"
        apply_evidence_gates([r],{"design_freshness_evidence":{"dimensions":dims}})
        d=r["factors"]["design_freshness"]
        self.assertEqual(d["state"],"uncertain")
        self.assertEqual(d["evidence_gate"]["reason"],"contradictory_modern_and_dated_design_evidence")


    def test_run115_specific_dated_indicators_are_recognized_but_do_not_lower_threshold(self):
        cues = {
            "legacy_typography_branding_desktop": "yes",
            "legacy_navigation_controls_desktop": "yes",
            "legacy_section_presentation_desktop": "yes",
        }
        evidence = {
            "legacy_typography_branding_desktop": (
                "Area: hero; Measurement: OCR text embedded in the background-image hero; "
                "OCR word-box coverage 16.1%; H1 37px."
            ),
            "legacy_navigation_controls_desktop": (
                "Area: header navigation; Measurement: image-based dropdown arrows from "
                "dropdown_arrow_main.png; 4 image controls among 7 links."
            ),
            "legacy_section_presentation_desktop": (
                "Area: services section; Measurement: 7 repeated image-overlay service cards "
                "with icon and text overlays."
            ),
        }
        dimensions = {
            "typography": {"status": "evidence_available", "observations": [
                {"measurements": {"font_sizes_px": [37, 16], "ocr_word_box_area_percent": 16.1}}]},
            "component_consistency": {"status": "evidence_available", "observations": [
                {"measurements": {"control_count": 7, "image_control_count": 4}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [
                {"measurements": {"section_count": 8, "rendered_images": 26}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [
                {"measurements": {"viewport_width": 1440, "document_width": 1440}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {
            "design_freshness_evidence": {"dimensions": dimensions}
        })
        design = replicate["factors"]["design_freshness"]
        reconciliation = design["evidence_gate"]["reconciliation"]
        self.assertEqual(reconciliation["dated_supporting_cue_ids"],
                         ["legacy_navigation_controls_desktop", "legacy_section_presentation_desktop"])
        self.assertEqual(reconciliation["dated_supporting_dimensions"],
                         ["component_consistency", "contemporary_presentation_patterns"])
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["severity"], "severe")

    def test_modern_indicator_allowlist_requires_specific_patterns_and_full_threshold(self):
        cues = {
            "modern_hierarchy_coherent": "yes",
            "modern_typography_coherent": "yes",
            "modern_component_system_consistent": "yes",
        }
        evidence = {
            "modern_hierarchy_coherent": (
                "Area: homepage hero; Measurement: asymmetric editorial grid; "
                "heading/body ratio 2.4 and 32px section gap."
            ),
            "modern_typography_coherent": (
                "Area: services section; Measurement: variable font axes; "
                "Inter 700/400 and 1.5 line-height."
            ),
            "modern_component_system_consistent": (
                "Area: footer contact; Measurement: token-driven component variants "
                "with shared interactive states; 8px radius and 16px padding."
            ),
        }
        dimensions = {
            "visual_hierarchy_composition": {"status": "evidence_available", "observations": [
                {"measurements": {"heading_body_ratio": 2.4}}]},
            "typography": {"status": "evidence_available", "observations": [
                {"measurements": {"font_size_px": 42}}]},
            "component_consistency": {"status": "evidence_available", "observations": [
                {"measurements": {"radius_px": 8}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [
                {"measurements": {"overflow_px": 0}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        apply_evidence_gates([replicate], {
            "design_freshness_evidence": {"dimensions": dimensions}
        })
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        self.assertEqual(design["evidence_gate"]["basis"],
                         "symmetric_dimension_specific_modern_evidence")
        self.assertEqual(
            design["evidence_gate"]["reconciliation"]["modern_supporting_dimensions"],
            ["component_consistency", "typography", "visual_hierarchy_composition"],
        )


    def test_structured_dated_cues_conflicting_with_actual_run116_narrative_remain_uncertain(self):
        cues = {
            "overall_visual_age_desktop": "yes",
            "legacy_typography_branding_desktop": "yes",
            "legacy_navigation_controls_desktop": "yes",
            "legacy_section_presentation_desktop": "yes",
            "legacy_color_surface_desktop": "yes",
            "multiple_areas_dated_desktop": "yes",
        }
        evidence = {
            "legacy_typography_branding_desktop": "Area: hero; Measurement: 37px uppercase H1 and 17px uppercase navigation.",
            "legacy_navigation_controls_desktop": "Area: header navigation; Measurement: 4 image-based dropdown arrows among 7 visible links.",
            "legacy_section_presentation_desktop": "Area: services section; Measurement: 3 repeated image-overlay service blocks.",
            "legacy_color_surface_desktop": "Area: navigation; Measurement: 135 color samples across 10 values.",
        }
        dimensions = {
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_sizes_px": [37, 17]}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"image_control_count": 4}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 3}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 135}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": cues,
                     "cue_evidence": evidence,
                     "design_freshness_justification": (
                         "Measured CSS shows coherent typography, consistent component styles, "
                         "consistent color palette, and no dated structural patterns. "
                         "No dated-design cues recur across two or more major areas.")}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dimensions}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertIsNone(design["severity"])
        self.assertEqual(design["evidence_gate"]["reason"], "narrative_structured_cue_conflict")
        self.assertEqual(design["evidence_gate"]["reconciliation"]["narrative_consistency"]["status"], "contradictory")
        self.assertFalse(replicate["evidence_coverage"]["score_eligible"])

    def test_all_caps_and_repeated_image_overlay_blocks_are_not_dated_indicators(self):
        from evidence_aware_scoring import _dated_visual_indicator
        self.assertFalse(_dated_visual_indicator(
            "legacy_typography_branding_desktop", "typography",
            "Area: navigation; Measurement: 25 all-caps labels in 17px Mulish."))
        self.assertFalse(_dated_visual_indicator(
            "legacy_section_presentation_desktop", "contemporary_presentation_patterns",
            "Area: services; Measurement: 3 repeated image-overlay service blocks with icon and text overlays."))

    def test_independent_dated_graphics_does_not_conflict_with_negative_navigation_cue(self):
        from evidence_aware_scoring import _design_narrative_consistency
        result = _design_narrative_consistency({
            "legacy_navigation_controls_desktop": "no",
            "dated_graphics_desktop": "yes",
        }, "Navigation controls are consistent and modern. The service cards use beveled graphics.")
        self.assertEqual(result["status"], "consistent_or_unresolved")
        self.assertEqual(result["specific_conflicting_cues"], [])

    def test_narrative_cannot_call_negative_navigation_cue_dated(self):
        from evidence_aware_scoring import _design_narrative_consistency
        result = _design_narrative_consistency({
            "legacy_navigation_controls_desktop": "no",
        }, "The navigation controls use a dated presentation.")
        self.assertEqual(result["status"], "contradictory")
        self.assertIn("legacy_navigation_controls_desktop", result["specific_conflicting_cues"])

    def test_negated_dated_navigation_pattern_agrees_with_negative_cue(self):
        from evidence_aware_scoring import _design_narrative_consistency
        result = _design_narrative_consistency({
            "legacy_navigation_controls_desktop": "no",
            "legacy_color_surface_desktop": "yes",
        }, "The color surface uses a dated saturated palette. Navigation controls use flat dropdown arrows rather than dated button styles.")
        self.assertEqual(result["status"], "consistent_or_unresolved")
        self.assertEqual(result["specific_conflicting_cues"], [])


    def test_repeated_descriptions_of_one_navigation_defect_count_as_one_family(self):
        cues = {
            "legacy_navigation_controls_desktop": "yes",
            "legacy_navigation_controls_mobile": "yes",
            "visual_inconsistency_desktop": "yes",
        }
        evidence = {
            "legacy_navigation_controls_desktop": "Area: header navigation; Measurement: image-based dropdown arrows on 4 controls.",
            "legacy_navigation_controls_mobile": "Area: header navigation; Measurement: sprite-based navigation controls repeated on 4 menu items.",
            "visual_inconsistency_desktop": "Area: header navigation; Measurement: image-sliced navigation treatment is repeated in the same menu component.",
        }
        dims = {
            "component_consistency": {"status": "evidence_available",
                "observations": [{"measurements": {"control_count": 8, "image_control_count": 4}}]},
            "layout_conventions": {"status": "evidence_available",
                "observations": [{"measurements": {"viewport_width": 390}}]},
            "typography": {"status": "evidence_available",
                "observations": [{"measurements": {"font_size_px": 16}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available",
                "observations": [{"measurements": {"section_count": 4}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dims}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "assessed")
        reconciliation = design["evidence_gate"]["reconciliation"]
        self.assertEqual(reconciliation["dated_indicator_families"], ["legacy_image_navigation"])
        self.assertEqual(reconciliation["dated_indicator_family_count"], 1)
        self.assertEqual(reconciliation["dated_evidence_root_count"], 1)

    def test_one_strong_legacy_navigation_pattern_can_establish_datedness_with_weak_corroboration(self):
        cues = {"legacy_navigation_controls_desktop": "yes", "legacy_typography_branding_desktop": "yes",
                "legacy_section_presentation_desktop": "yes", "legacy_color_surface_desktop": "yes"}
        evidence = {
            "legacy_navigation_controls_desktop": "Area: header navigation; Measurement: four image-based dropdown arrows loaded from dropdown_arrow_main.png, replacing text/CSS disclosure controls.",
            "legacy_typography_branding_desktop": "Area: hero; Measurement: all-caps branding and mixed heading/body font families, Mulish and Arial.",
            "legacy_section_presentation_desktop": "Area: services section; Measurement: 6 repeated image-overlay service cards.",
            "legacy_color_surface_desktop": "Area: footer; Measurement: earth-tone palette with 12 sampled colors.",
        }
        dims = {
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 7, "image_control_count": 4}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_families": ["Mulish", "Arial"], "font_size_px": 17}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 6}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 12}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dims}})
        design = replicate["factors"]["design_freshness"]
        reconciliation = design["evidence_gate"]["reconciliation"]
        self.assertEqual(design["state"], "assessed", reconciliation)
        self.assertEqual(design["severity"], "severe")
        self.assertEqual(reconciliation["dated_evidence_root_count"], 1)
        self.assertGreaterEqual(reconciliation["weak_dated_corroborator_count"], 2)
        self.assertEqual(design["evidence_confidence"], "high")

    def test_repeated_descriptions_of_same_strong_pattern_collapse_to_one_root(self):
        cues = {"legacy_navigation_controls_desktop": "yes", "legacy_navigation_controls_mobile": "yes"}
        evidence = {
            "legacy_navigation_controls_desktop": "Area: header navigation; Measurement: image-based dropdown arrows on four controls.",
            "legacy_navigation_controls_mobile": "Area: mobile navigation; Measurement: the same sprite-based dropdown arrows repeated on four controls.",
        }
        dims = {
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 8, "image_control_count": 4}}]},
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size_px": 16}}]},
            "layout_conventions": {"status": "evidence_available", "observations": [{"measurements": {"viewport_width": 390}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 10}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dims}})
        reconciliation = replicate["factors"]["design_freshness"]["evidence_gate"]["reconciliation"]
        self.assertEqual(reconciliation["dated_evidence_root_count"], 1)
        self.assertEqual(reconciliation["dated_indicator_family_count"], 1)

    def test_uncertainty_preserves_candidate_severity_instead_of_implying_zero_datedness(self):
        replicate = {"replicate": 1, "factors": self.factors(), "cue_answers": {}, "cue_evidence": {}}
        replicate["factors"]["design_freshness"]["severity"] = "moderate"
        apply_evidence_gates([replicate], {})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertIsNone(design["severity"])
        self.assertEqual(design["candidate_severity"], "moderate")
        self.assertEqual(design["evidence_confidence"], "unresolved")

    def test_multiple_weak_indicators_do_not_accumulate_into_dated_design(self):
        cues = {
            "legacy_typography_branding_desktop": "yes",
            "legacy_navigation_controls_desktop": "yes",
            "legacy_section_presentation_desktop": "yes",
            "legacy_color_surface_desktop": "yes",
        }
        evidence = {
            "legacy_typography_branding_desktop": "Area: hero; Measurement: all-caps branding and 17px labels.",
            "legacy_navigation_controls_desktop": "Area: header navigation; Measurement: uppercase navigation and simple image icon.",
            "legacy_section_presentation_desktop": "Area: services; Measurement: 6 repeated image-overlay service cards.",
            "legacy_color_surface_desktop": "Area: footer; Measurement: earth-tone palette with 12 sampled colors.",
        }
        dims = {
            "typography": {"status": "evidence_available", "observations": [{"measurements": {"font_size_px": 17}}]},
            "component_consistency": {"status": "evidence_available", "observations": [{"measurements": {"control_count": 7}}]},
            "contemporary_presentation_patterns": {"status": "evidence_available", "observations": [{"measurements": {"section_count": 6}}]},
            "color_visual_consistency": {"status": "evidence_available", "observations": [{"measurements": {"color_sample_count": 12}}]},
        }
        replicate = {"replicate": 1, "factors": self.factors(),
                     "cue_answers": cues, "cue_evidence": evidence}
        replicate["factors"]["design_freshness"]["severity"] = "severe"
        apply_evidence_gates([replicate], {"design_freshness_evidence": {"dimensions": dims}})
        design = replicate["factors"]["design_freshness"]
        self.assertEqual(design["state"], "uncertain")
        self.assertEqual(design["evidence_gate"]["reason"], "dated_design_claim_not_grounded")


if __name__ == "__main__":
    unittest.main()

# Regression coverage for six-dimension, multi-area design freshness evidence.
