import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nim_text_evidence_adapter import compact_evidence_packet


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
    assert packet["factor_evidence_bridge"] == bridge
    assert packet["factor_evidence_bridge"]["hero_imagery"]["by_viewport"]["desktop"]["service_relevance_evidence"]["state"] == "service_context_alignment_detected"
    assert packet["factor_evidence_bridge"]["image_quality"]["content_asset_evidence"][0]["review_eligible"] is True
    assert packet["factor_evidence_bridge"]["interactions"]["outcome_classification"]["inconclusive_timeout_count"] == 3
    assert packet["interaction_functional_audit"]["outcome_classification"]["verified_failure_count"] == 1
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
    assert all(len(view["ocr_text"]) <= 2200 for view in packet["views"].values())
    assert all(len(view["regional_crops"][0]["ocr_text"]) <= 300
               for view in packet["views"].values())
    assert packet["image_payloads_sent_to_nim"] is False
