from factor_evidence_bridge import build_factor_evidence_bridge


def test_bridge_preserves_hero_viewport_and_image_measurements_without_scoring():
    hero = {"hero_imagery": {
        "status": "captioned", "candidate_count": 2,
        "image_quality": {"assets": [{
            "asset_id": "a1", "review_eligible": True, "role": "content_image_candidate",
            "natural_dimensions_px": {"width": 800, "height": 600},
            "rendered_dimensions_px": {"width": 1200, "height": 900},
            "upscale_ratio": {"width": 1.5, "height": 1.5},
            "technical_quality_screening": {"laplacian_variance_sharpness_proxy": 42.0},
            "semantic_subject_evidence": {"caption": "a stone patio", "caption_status": "complete"},
        }]},
        "by_viewport": {
            "desktop": {"status": "observed", "local_captions": ["stone patio and pool"],
                        "caption_error": {"stage": "processor_load", "error_type": "ValueError"},
                        "rendered_area_percent_of_viewport": 88.5, "ocr_word_box_area_percent": 12.0},
            "mobile": {"status": "observed", "local_captions": ["pool and stone patio"],
                       "rendered_area_percent_of_viewport": 90.0},
        },
        "cross_viewport": {"desktop_mobile_caption_token_overlap": 0.5},
    }}
    assets = {"retrieval_error_count": 0, "assets": [{
        "asset_id": "a1", "source_url": "https://example.com/a.jpg", "alt": "patio",
        "natural_dimensions_px": {"width": 800, "height": 600},
        "rendered_dimensions_px": {"width": 1200, "height": 900},
        "upscale_ratio": {"width": 1.5, "height": 1.5},
        "technical_quality_screening": {"laplacian_variance_sharpness_proxy": 42.0},
        "semantic_subject_evidence": {"caption": "a stone patio", "caption_status": "complete"},
    }]}
    metrics = {"region_count": 1, "regions": [{
        "view": "desktop_top", "alt": "patio", "visible_coverage_ratio": 1.0,
        "natural_dimensions_px": {"width": 800, "height": 600},
        "upscale_ratio": {"width": 1.5, "height": 1.5},
        "cv": {"laplacian_variance_sharpness_proxy": 42.0},
    }]}
    result = build_factor_evidence_bridge(hero, assets, metrics)
    assert result["hero_imagery"]["by_viewport"]["desktop"]["captions"] == ["stone patio and pool"]
    assert result["hero_imagery"]["by_viewport"]["desktop"]["caption_error"] == {
        "stage": "processor_load", "error_type": "ValueError"}
    assert result["image_quality"]["content_asset_evidence"][0]["upscale_ratio"]["width"] == 1.5
    assert result["image_quality"]["review_eligible_asset_count"] == 1
    assert result["image_quality"]["rendered_regions"][0]["view"] == "desktop_top"
    assert result["scoring"]["factor_severities_assigned"] is False
    assert result["privacy"]["image_bytes_sent_to_nim"] is False


def test_bridge_preserves_per_asset_evidence_readiness_and_aesthetic_limit():
    review = {"image_quality": {
        "assets": [{"asset_id": "p1", "review_eligible": True,
                    "evidence_readiness": {"technical": "measured", "semantic": "caption_available",
                                           "aesthetic": "not_assessed_by_technical_proxies"}}],
        "technical_evidence_ready_asset_count": 1,
        "semantic_caption_ready_asset_count": 1,
        "aesthetic_assessment_status": "not_assessed_requires_explicit_visual_or_human_reference_evidence"}}
    result = build_factor_evidence_bridge(review, {"assets": []}, {})
    quality = result["image_quality"]
    assert quality["content_asset_evidence"][0]["evidence_readiness"]["aesthetic"] == "not_assessed_by_technical_proxies"
    assert quality["technical_evidence_ready_asset_count"] == 1
    assert quality["aesthetic_assessment_status"].startswith("not_assessed")

def test_bridge_marks_missing_interaction_audit_as_unverified():
    result = build_factor_evidence_bridge({}, {}, {})
    assert result["interactions"]["audit_status"] == "not_run"
    assert "does not establish behavior" in result["interactions"]["interpretation_limit"]
    assert result["scoring"]["v25_evaluator_unchanged"] is True


def test_bridge_includes_tri_state_interaction_outcomes():
    audit = {
        "schema_version": "safe-functional-interaction-audit-v1",
        "outcome_classification": {
            "verified_success_count": 3, "verified_failure_count": 1,
            "inconclusive_timeout_count": 2, "tested_outcome_count": 6,
            "factor_severity_assigned": False,
        },
        "summary": {"same_origin_click_test_count": 6},
        "viewports": [],
    }
    result = build_factor_evidence_bridge({}, {}, {}, audit)
    outcomes = result["interactions"]["outcome_classification"]
    assert outcomes["verified_success_count"] == 3
    assert outcomes["verified_failure_count"] == 1
    assert outcomes["inconclusive_timeout_count"] == 2
    assert result["scoring"]["factor_severities_assigned"] is False


def test_bridge_carries_six_dimension_design_freshness_evidence():
    design = {
        "status": "evidence_collected",
        "assessment": "not_scored",
        "calibration": {"status": "not_calibrated"},
        "dimension_count": 6,
        "dimensions_with_evidence": 6,
        "dimensions": {"typography": {"status": "evidence_available", "observations": [
            {"measurements": {"font_sizes_px": [14, 24]}}
        ]}},
        "by_viewport": {"desktop": {"capture_width": 1440}},
        "capture_view_count": 12,
        "evidence_sources": ["browser_dom", "computed_css"],
    }
    result = build_factor_evidence_bridge({}, {}, {}, design_freshness_evidence=design)
    assert result["design_freshness"]["dimensions_with_evidence"] == 6
    assert result["design_freshness"]["dimensions"]["typography"]["observations"][0]["measurements"]["font_sizes_px"] == [14, 24]
    assert result["design_freshness"]["calibration"]["status"] == "not_calibrated"
    assert "does not assign design age" in result["design_freshness"]["interpretation_limit"]
