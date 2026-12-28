"""Regression coverage for factor evidence bridge delivery with canonical deduplication."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nim_text_evidence_adapter as adapter  # noqa: E402


def test_factor_evidence_bridge_is_resolvable_when_top_level_copy_is_a_reference():
    bridge = {
        "schema_version": "factor-evidence-bridge-v1",
        "hero_imagery": {"caption_status": "complete", "caption": "A stone patio project"},
        "image_quality": {"content_asset_evidence": [{"asset_id": "asset-1", "review_eligible": True}]},
        "interactions": {"outcome_classification": {"verified_success": 2, "verified_failure": 0}},
    }
    packet = {
        "derived_visual_signals": {"factor_evidence_bridge": bridge},
        "factor_evidence_bridge": bridge,
        "views": {"desktop_top": {"ocr_text": "Welcome"}},
    }

    compacted = adapter.compact_evidence_packet(packet)
    # Traversal sees the nested copy first, so the top-level copy is a reference.
    assert "$evidence_ref" in compacted["factor_evidence_bridge"]

    resolved = adapter.resolve_evidence_references(compacted)
    assert resolved["factor_evidence_bridge"] == bridge
    assert resolved["factor_evidence_bridge"]["schema_version"] == "factor-evidence-bridge-v1"

    # The compact prompt packet still contains the complete canonical value.
    serialized_packet = json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
    serialized_bridge = json.dumps(bridge, ensure_ascii=False, separators=(",", ":"))
    assert serialized_bridge in serialized_packet


def test_factor_evidence_bridge_resolver_rejects_missing_canonical_record():
    packet = {"factor_evidence_bridge": {"$evidence_ref": "ev_missing"},
              "$canonical_evidence_objects": {}}
    try:
        adapter.resolve_evidence_references(packet)
    except ValueError as exc:
        assert "Unresolved canonical evidence reference" in str(exc)
    else:
        raise AssertionError("Missing canonical bridge reference must fail closed")
