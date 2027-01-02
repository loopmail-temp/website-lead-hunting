import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nim_text_evidence_adapter import compact_evidence_packet
from nim_text_evidence_adapter import (
    EVIDENCE_BATCH_COMPLETION_TOKENS,
    EVIDENCE_BATCH_MAX_PROMPT_TOKENS,
    _estimate_evidence_batch_prompt_tokens,
    _raise_if_evidence_batch_truncated,
)


def test_compact_packet_keeps_factor_evidence_bridge_as_top_level_prompt_evidence():
    bridge = {
        "schema_version": "factor-evidence-bridge-v1",
        "hero_imagery": {"by_viewport": {"desktop": {"service_relevance_evidence": {"state": "service_context_alignment_detected"}}}},
        "image_quality": {"review_eligible_asset_count": 1, "content_asset_evidence": [{"asset_id": "asset-1", "review_eligible": True}]},
        "interactions": {"outcome_classification": {"verified_success_count": 2, "verified_failure_count": 1, "inconclusive_timeout_count": 3}},
    }
    packet = compact_evidence_packet({
        "evidence_mode": "ocr_dom_cv_text_only",
        "views": {},
        "browser_dom_ground_truth": {},
        "factor_evidence_bridge": bridge,
        "interaction_functional_audit": {"outcome_classification": bridge["interactions"]["outcome_classification"]},
        "derived_visual_signals": {"factor_evidence_bridge": bridge},
    })
    from nim_text_evidence_adapter import resolve_evidence_references
    restored = resolve_evidence_references(packet)
    assert restored["factor_evidence_bridge"] == bridge
    assert restored["factor_evidence_bridge"]["hero_imagery"]["by_viewport"]["desktop"]["service_relevance_evidence"]["state"] == "service_context_alignment_detected"
    assert restored["factor_evidence_bridge"]["image_quality"]["content_asset_evidence"][0]["review_eligible"] is True
    assert restored["factor_evidence_bridge"]["interactions"]["outcome_classification"]["inconclusive_timeout_count"] == 3
    # This small wrapper is not profitable to reference on its own.
    assert restored["interaction_functional_audit"]["outcome_classification"] == bridge["interactions"]["outcome_classification"]
    assert packet["image_payloads_sent_to_nim"] is False


def test_compaction_preserves_all_twelve_view_ids_with_bounded_ocr_payload():
    view_ids = (
        "desktop_top", "desktop_mid", "desktop_lower", "desktop_bottom",
        "mobile_top", "mobile_mid", "mobile_lower", "mobile_bottom",
        "desktop_scroll_sequence", "mobile_scroll_sequence",
        "desktop_bottom_text_detail", "mobile_bottom_text_detail",
    )
    packet = compact_evidence_packet({
        "views": {
            name: {
                "dimensions_px": [1440, 4000],
                "ocr_text": "evidence " * 900,
                "ocr_words": [],
                "regional_crops": [
                    {"crop_id": "header_navigation", "bounds_px": [0, 0, 1440, 500],
                     "ocr_text": "regional evidence " * 100, "ocr_word_count": 100,
                     "ocr_mean_confidence": 90}
                ],
            } for name in view_ids
        },
        "browser_dom_ground_truth": {},
        "capture_view_inventory": list(view_ids),
    })
    assert tuple(packet["views"]) == view_ids
    assert packet["capture_view_inventory"] == list(view_ids)
    from nim_text_evidence_adapter import resolve_evidence_references
    restored = resolve_evidence_references(packet)
    assert all(view["ocr_text"] == "evidence " * 900 for view in restored["views"].values())
    assert restored["views"]["desktop_top"]["regional_crops"][0]["ocr_text"] == "regional evidence " * 100
    for name in view_ids:
        reference = packet["views"][name]["regional_crops"]
        assert reference["$evidence_ref"].startswith("ev_")
        assert reference["$canonical_path"] == "$.views.desktop_top.regional_crops"
        assert reference["$occurrence_path"] == f"$.views.{name}.regional_crops"
    assert packet["image_payloads_sent_to_nim"] is False



def test_compaction_bounds_nested_derived_signals_and_bridge_after_final_assembly():
    import json

    views = {
        f"view_{index}": {
            "dimensions_px": [1440, 4000],
            "ocr_text": "page evidence " * 1000,
            "ocr_words": [
                {"text": "evidence", "confidence": 90, "box_px": [i, i * 2, 40, 12]}
                for i in range(160)
            ],
            "regional_crops": [
                {"crop_id": f"crop-{j}", "ocr_text": "regional " * 500,
                 "ocr_word_count": 500, "ocr_mean_confidence": 88,
                 "bounds_px": [0, j * 100, 1440, 300]}
                for j in range(4)
            ],
        } for index in range(12)
    }
    packet = compact_evidence_packet({
        "views": views,
        "browser_dom_ground_truth": {
            viewport: {
                "body_text": "body " * 2000,
                "text_blocks": [{"text": "paragraph " * 100, "fontSize": "16px"} for _ in range(80)],
                "headings": [{"text": "heading " * 100, "fontSize": "30px"} for _ in range(40)],
            } for viewport in ("desktop", "mobile")
        },
        "derived_visual_signals": {
            "image_region_metrics": {"regions": [
                {"asset": str(i), "description": "measurement " * 100}
                for i in range(100)
            ]},
            "hero_visual_evidence": {"captions": ["caption " * 100 for _ in range(100)]},
        },
        "factor_evidence_bridge": {
            "schema_version": "factor-evidence-bridge-v1",
            "image_quality": {"content_asset_evidence": [
                {"asset_id": str(i), "caption": "asset " * 100}
                for i in range(100)
            ]},
        },
        "capture_view_inventory": list(views),
    })

    from nim_text_evidence_adapter import resolve_evidence_references
    restored = resolve_evidence_references(packet)
    assert len(restored["views"]) == 12
    assert restored["capture_view_inventory"] == list(views)
    assert len(restored["derived_visual_signals"]["image_region_metrics"]["regions"]) == 100
    assert len(restored["factor_evidence_bridge"]["image_quality"]["content_asset_evidence"]) == 100
    assert len(restored["browser_dom_ground_truth"]["desktop"]["text_blocks"]) == 80
    assert len(restored["browser_dom_ground_truth"]["desktop"]["headings"]) == 40
    for viewport in ("desktop", "mobile"):
        # This list is larger than one bounded canonical record. Keep it inline
        # so a reference never points to a value fragmented across model calls.
        headings_inline = packet["browser_dom_ground_truth"][viewport]["headings"]
        assert isinstance(headings_inline, list)
        assert len(headings_inline) == 40
    assert len(restored["views"]["view_0"]["ocr_words"]) == 160
    assert restored["views"]["view_0"]["ocr_text"] == "page evidence " * 1000



def test_deduplication_references_exact_repeated_evidence_without_removing_occurrences():
    from nim_text_evidence_adapter import compact_evidence_packet

    repeated = {
        "label": "same measured navigation control",
        "bounds": {"x": 12, "y": 24, "width": 300, "height": 48},
        "measurements": {"font_size": 16, "touch_target": 48, "visible": True},
        "independent_observations": [
            {"source": "viewport", "detail": "measured navigation geometry " * 8}
            for _ in range(6)
        ],
    }
    source = {
        "views": {
            "desktop_top": {"controls": [repeated, dict(repeated)]},
            "mobile_top": {"controls": [dict(repeated)]},
        },
        "unique_datedness_evidence": {
            "dated_pattern": "legacy navigation controls",
            "independent_indicator_count": 2,
        },
    }
    compact = compact_evidence_packet(source)

    assert len(compact["views"]["desktop_top"]["controls"]) == 2
    references_by_path = {
        "$.views.desktop_top.controls[0]": compact["views"]["desktop_top"]["controls"][0],
        "$.views.desktop_top.controls[1]": compact["views"]["desktop_top"]["controls"][1],
        "$.views.mobile_top.controls[0]": compact["views"]["mobile_top"]["controls"][0],
    }
    for occurrence_path, reference in references_by_path.items():
        assert reference["$evidence_ref"].startswith("ev_")
        assert reference["$canonical_path"] == "$.views.desktop_top.controls[0]"
        assert reference["$occurrence_path"] == occurrence_path
    assert compact["unique_datedness_evidence"] == source["unique_datedness_evidence"]


def test_deduplication_preserves_all_twelve_view_keys_and_inventory():
    from nim_text_evidence_adapter import _deduplicate_prompt_evidence

    view_ids = (
        "desktop_top", "desktop_mid", "desktop_lower", "desktop_bottom",
        "mobile_top", "mobile_mid", "mobile_lower", "mobile_bottom",
        "desktop_scroll_sequence", "mobile_scroll_sequence",
        "desktop_bottom_text_detail", "mobile_bottom_text_detail",
    )
    shared = {"measurement": "identical capture metadata", "viewport": [1440, 900], "note": "x" * 300}
    source = {
        "views": {name: {"capture": dict(shared), "ocr_text": f"unique evidence {name}"}
                  for name in view_ids},
        "capture_view_inventory": list(view_ids),
    }
    compact = compact_evidence_packet(source)

    assert tuple(compact["views"]) == view_ids
    assert compact["capture_view_inventory"] == list(view_ids)
    from nim_text_evidence_adapter import resolve_evidence_references
    for name in view_ids:
        capture_ref = compact["views"][name]["capture"]
        assert capture_ref["$evidence_ref"].startswith("ev_")
        assert capture_ref["$canonical_path"] == "$.views.desktop_top.capture"
        assert capture_ref["$occurrence_path"] == f"$.views.{name}.capture"
    assert resolve_evidence_references(compact)["views"]["desktop_top"]["capture"] == shared
    assert all(compact["views"][name]["ocr_text"] == f"unique evidence {name}"
               for name in view_ids)


def test_design_freshness_consistency_check_flags_structured_yes_vs_narrative_no():
    from nim_text_evidence_adapter import reconcile_design_freshness_consistency

    result = reconcile_design_freshness_consistency(
        {"dated_nav_controls_desktop": "yes"},
        "No dated design is established; the hierarchy is coherent.",
        {},
        ["dated_nav_controls_desktop"],
    )

    assert result["status"] == "structured_narrative_conflict"
    assert result["narrative_conflict_detected"] is True
    assert result["dated_positive_cues"] == ["dated_nav_controls_desktop"]


def test_design_freshness_consistency_check_accepts_aligned_dated_judgment():
    from nim_text_evidence_adapter import reconcile_design_freshness_consistency

    result = reconcile_design_freshness_consistency(
        {"dated_nav_controls_desktop": "yes"},
        "A dated navigation style is clearly present in the header.",
        {"status": "consistent", "dated_pattern_families": ["legacy navigation"]},
        ["dated_nav_controls_desktop"],
    )

    assert result["status"] == "consistent"
    assert result["narrative_conflict_detected"] is False



def test_evidence_batch_uses_compact_completion_budget_in_preflight():
    assert EVIDENCE_BATCH_COMPLETION_TOKENS == 4_096
    assert EVIDENCE_BATCH_MAX_PROMPT_TOKENS == 131_072
    assert _estimate_evidence_batch_prompt_tokens("prompt", lambda _: 18_650) == 22_746


def test_evidence_batch_truncation_still_fails_closed_without_repair():
    batch = {"batch_index": 0, "batch_count": 3}
    truncated = {
        "choices": [{"finish_reason": "length"}],
        "usage": {"completion_tokens": 4_096},
    }
    import pytest
    with pytest.raises(ValueError, match="truncated at the completion limit"):
        _raise_if_evidence_batch_truncated(truncated, '{"observations":[', batch)

    complete = {"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 120}}
    assert _raise_if_evidence_batch_truncated(complete, '{"observations":[]}', batch) is None


def test_nim_prompt_projection_omits_only_verified_diagnostics_and_derived_ocr_text():
    import copy
    import hashlib
    import json
    import pytest
    from nim_text_evidence_adapter import build_nim_prompt_packet

    view_ids = (
        "desktop_top", "desktop_mid", "desktop_lower", "desktop_bottom",
        "mobile_top", "mobile_mid", "mobile_lower", "mobile_bottom",
        "desktop_scroll_sequence", "mobile_scroll_sequence",
        "desktop_bottom_text_detail", "mobile_bottom_text_detail",
    )
    views = {}
    for view_id in view_ids:
        crop_words = [{"text": "Header", "confidence": 92}, {"text": "Services", "confidence": 88}]
        views[view_id] = {
            "ocr_text": "Primary words",
            "ocr_words": [{"text": "Primary"}, {"text": "words"}],
            "regional_ocr_text": "Header Services",
            "regional_crops": [{
                "crop_id": "header_navigation",
                "ocr_text": "Header Services",
                "ocr_words": crop_words,
                "bounds_px": [0, 0, 1440, 500],
            }],
            "dimensions_px": [1440, 4000],
        }
    source = {
        "views": views,
        "capture_view_inventory": list(view_ids),
        "browser_dom_ground_truth": {"desktop": {"headings": [{"text": "Services"}]}},
        "navigation_quality_evidence": {"nested_depth": 2, "labels": ["Services"]},
        "phase1_layout_diagnostics": {
            "diagnostic_only": True,
            "scoring_eligibility": "diagnostic_only",
            "profiles": [{"measurement_status": "observed", "overflow_px": 0}],
        },
    }
    original = copy.deepcopy(source)
    expected_source_hash = hashlib.sha256(
        json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    projected = build_nim_prompt_packet(source)

    assert source == original  # projection never mutates the audit packet
    assert "phase1_layout_diagnostics" not in projected
    assert projected["$prompt_projection"]["source_packet_sha256"] == expected_source_hash
    assert projected["$prompt_projection"]["excluded_diagnostic_fields"][0]["path"] == [
        "phase1_layout_diagnostics"
    ]
    assert projected["$prompt_projection"]["original_evidence_retained_in_audit_artifact"] is True
    assert tuple(projected["views"]) == view_ids
    assert projected["capture_view_inventory"] == list(view_ids)
    assert projected["browser_dom_ground_truth"] == source["browser_dom_ground_truth"]
    assert projected["navigation_quality_evidence"] == source["navigation_quality_evidence"]
    for view_id in view_ids:
        view = projected["views"][view_id]
        assert "ocr_text" not in view
        assert "regional_ocr_text" not in view
        assert view["ocr_words"] == source["views"][view_id]["ocr_words"]
        crop = view["regional_crops"][0]
        assert "ocr_text" not in crop
        assert crop["ocr_words"] == source["views"][view_id]["regional_crops"][0]["ocr_words"]


def test_nim_prompt_projection_fails_closed_on_unverified_or_changed_derived_text():
    import pytest
    from nim_text_evidence_adapter import build_nim_prompt_packet

    with pytest.raises(ValueError, match="explicit diagnostic_only"):
        build_nim_prompt_packet({
            "phase1_layout_diagnostics": {"status": "observed", "profiles": []}
        })

    with pytest.raises(ValueError, match="does not match retained OCR words"):
        build_nim_prompt_packet({
            "views": {"desktop_top": {
                "ocr_text": "not the retained words",
                "ocr_words": [{"text": "different"}],
            }}
        })


def test_nim_evidence_partition_reserves_full_completion_allowance():
    from nim_text_evidence_adapter import (
        EVIDENCE_BATCH_RESERVED_PROMPT_TOKENS,
        _evidence_batch_input_budget,
    )

    assert EVIDENCE_BATCH_COMPLETION_TOKENS == 4_096
    assert _evidence_batch_input_budget() == 126_976
    assert _evidence_batch_input_budget() + EVIDENCE_BATCH_COMPLETION_TOKENS == 131_072
    assert EVIDENCE_BATCH_RESERVED_PROMPT_TOKENS == 1_024
    assert _evidence_batch_input_budget() - EVIDENCE_BATCH_RESERVED_PROMPT_TOKENS == 125_952


def test_nim_prompt_projection_preserves_structured_ocr_rubric_suffix():
    from nim_text_evidence_adapter import build_nim_prompt_packet

    words = [{"text": "Header"}, {"text": "Services"}]
    source = {"views": {"desktop_top": {
        "ocr_words": words,
        "ocr_text": 'Header Services\nSTRUCTURED OCR RUBRIC CHECKS: {"desktop":{"viewport":{"width":1440}}}',
    }}}
    projected = build_nim_prompt_packet(source)
    view = projected["views"]["desktop_top"]
    assert "ocr_text" not in view
    assert view["ocr_words"] == words
    assert view["structured_ocr_rubric_checks"] == {"desktop": {"viewport": {"width": 1440}}}


def test_evidence_batch_prompt_uses_exact_repacked_observation_cap():
    import pytest
    from nim_text_evidence_adapter import build_evidence_batch_prompt

    prompt = build_evidence_batch_prompt(
        {"batch_index": 0, "max_observations": 3, "atoms": []}, {}
    )
    assert "Return at most 3 observations total for this batch" in prompt
    default_prompt = build_evidence_batch_prompt({"atoms": []}, {})
    assert "Return at most 16 observations total for this batch" in default_prompt

    for invalid in (0, 17, "3", True, None):
        with pytest.raises(ValueError, match="integer from 1 to 16"):
            build_evidence_batch_prompt({"max_observations": invalid, "atoms": []}, {})

def test_nim_observation_overflow_is_bounded_and_still_validates_grounding():
    from nim_token_aware_pipeline import validate_batch_observations

    batch = {"batch_index": 0, "atoms": [{"path": ["evidence"], "value": "grounded"}]}
    result = {"observations": [
        {"cue_id": "cue_a", "source_path": ["evidence"], "observation": f"finding {i}"}
        for i in range(18)
    ]}

    validated = validate_batch_observations(result, batch, ["cue_a"], max_observations=16)

    assert len(validated["observations"]) == 16
    assert validated["observations"][0]["observation"] == "finding 0"
    assert validated["observations"][-1]["observation"] == "finding 15"


def test_nim_observation_overflow_does_not_bypass_unknown_cue_validation():
    import pytest
    from nim_token_aware_pipeline import validate_batch_observations

    batch = {"batch_index": 0, "atoms": [{"path": ["evidence"], "value": "grounded"}]}
    result = {"observations": [
        {"cue_id": "unknown", "source_path": ["evidence"], "observation": f"finding {i}"}
        for i in range(18)
    ]}

    with pytest.raises(ValueError, match="unknown cue_id"):
        validate_batch_observations(result, batch, ["cue_a"], max_observations=16)


def test_nim_observation_overflow_validates_discarded_tail_items():
    import pytest
    from nim_token_aware_pipeline import validate_batch_observations

    batch = {"batch_index": 0, "atoms": [{"path": ["evidence"], "value": "grounded"}]}
    valid = {"cue_id": "cue_a", "source_path": ["evidence"], "observation": "grounded finding"}
    result = {"observations": [
        {**valid, "observation": f"finding {i}"} for i in range(16)
    ] + [{"cue_id": "unknown", "source_path": ["evidence"], "observation": "bad tail"}]}

    with pytest.raises(ValueError, match="unknown cue_id"):
        validate_batch_observations(result, batch, ["cue_a"], max_observations=16)


def test_nim_observation_overflow_validates_discarded_tail_source_path():
    import pytest
    from nim_token_aware_pipeline import validate_batch_observations

    batch = {"batch_index": 0, "atoms": [{"path": ["evidence"], "value": "grounded"}]}
    result = {"observations": [
        {"cue_id": "cue_a", "source_path": ["evidence"], "observation": f"finding {i}"}
        for i in range(16)
    ] + [{"cue_id": "cue_a", "source_path": ["invented"], "observation": "bad tail"}]}

    with pytest.raises(ValueError, match="source_path not grounded"):
        validate_batch_observations(result, batch, ["cue_a"], max_observations=16)
