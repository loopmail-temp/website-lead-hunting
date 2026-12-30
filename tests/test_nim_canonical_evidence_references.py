from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nim_text_evidence_adapter as adapter


class CanonicalEvidenceReferenceTests(unittest.TestCase):
    def make_packet(self):
        repeated = {
            "ocr_text": "A complete repeated OCR passage with enough characters to qualify. " * 80,
            "ocr_words": [{"text": "Contact", "box_px": [10, 20, 50, 12], "confidence": 98.0}],
            "source": {"view": "desktop_top", "region": "header", "coordinates": [10, 20, 60, 12]},
        }
        return {
            "candidate_id": "fixture-candidate",
            "views": {
                "desktop_top": {"ocr": repeated, "datedness": {"cue": "legacy navigation", "source_view": "desktop_top"}},
                "desktop_mid": {"ocr": copy.deepcopy(repeated), "datedness": {"cue": "dated divider", "source_view": "desktop_mid"}},
                "desktop_lower": {"ocr_text": "Unique lower page evidence.", "ocr_words": [{"text": "Unique lower page evidence."}]},
                "desktop_bottom": {"ocr_text": "Unique desktop footer evidence.", "ocr_words": [{"text": "Unique desktop footer evidence."}]},
                "mobile_top": {"ocr_text": "Unique mobile top evidence.", "ocr_words": [{"text": "Unique mobile top evidence."}]},
                "mobile_mid": {"ocr_text": "Unique mobile mid evidence.", "ocr_words": [{"text": "Unique mobile mid evidence."}]},
                "mobile_lower": {"ocr_text": "Unique mobile lower evidence.", "ocr_words": [{"text": "Unique mobile lower evidence."}]},
                "mobile_bottom": {"ocr_text": "Unique mobile footer evidence.", "ocr_words": [{"text": "Unique mobile footer evidence."}]},
                "desktop_scroll_sequence": {"positions": [0, 900, 1800]},
                "mobile_scroll_sequence": {"positions": [0, 700, 1400]},
                "desktop_bottom_text_detail": {"ocr_text": "Small dated footer text at x=18 y=790.", "ocr_words": [{"text": "Small dated footer text at x=18 y=790."}]},
                "mobile_bottom_text_detail": {"ocr_text": "Small dated footer text at x=12 y=810.", "ocr_words": [{"text": "Small dated footer text at x=12 y=810."}]},
            },
            "datedness_evidence": {
                "indicator": "legacy gradient and compact navigation",
                "source_locations": [
                    {"view": "desktop_top", "path": "$.views.desktop_top.ocr"},
                    {"view": "desktop_mid", "path": "$.views.desktop_mid.ocr"},
                ],
            },
        }

    def test_compact_only_mode_bypasses_deduplication_and_keeps_repeats_inline(self):
        original = self.make_packet()
        previous = adapter.DEDUPLICATE_NIM_EVIDENCE
        try:
            adapter.DEDUPLICATE_NIM_EVIDENCE = False
            prepared = adapter.prepare_nim_evidence_packet(original)
        finally:
            adapter.DEDUPLICATE_NIM_EVIDENCE = previous

        self.assertNotIn("$canonical_evidence_objects", prepared)
        self.assertNotIn("$evidence_reference_format", prepared)
        self.assertEqual(prepared["views"]["desktop_top"]["ocr"],
                         prepared["views"]["desktop_mid"]["ocr"])
        self.assertEqual(len(prepared["views"]), 12)
        self.assertFalse(prepared["screenshots_sent_to_nim"])
        self.assertFalse(prepared["image_payloads_sent_to_nim"])

    def test_compact_only_card_evidence_keeps_repeated_structures_inline(self):
        original = self.make_packet()
        previous = adapter.CURRENT_RAW_PACKET
        try:
            adapter.CURRENT_RAW_PACKET = original
            prompt = adapter.compact_card_evidence_text()
        finally:
            adapter.CURRENT_RAW_PACKET = previous
        self.assertIn('"desktop_top"', prompt)
        self.assertIn('"desktop_mid"', prompt)
        self.assertNotIn('$evidence_ref', prompt)
        self.assertNotIn('$canonical_evidence_objects', prompt)

    def test_compact_only_batch_prompt_does_not_expect_canonical_references(self):
        prompt = adapter.build_evidence_batch_prompt(
            {"batch_index": 0, "batch_count": 1, "atoms": [{"path": ["views", "desktop_top"], "value": {"text": "inline"}}]},
            {"layout": [{"id": "layout", "question": "What is present?"}]},
        )
        self.assertIn("Repeated evidence structures remain inline", prompt)
        self.assertNotIn("canonical object record", prompt)

    def test_deduplication_can_be_reenabled_without_changing_compaction_helper(self):
        original = self.make_packet()
        previous = adapter.DEDUPLICATE_NIM_EVIDENCE
        try:
            adapter.DEDUPLICATE_NIM_EVIDENCE = True
            prepared = adapter.prepare_nim_evidence_packet(original)
        finally:
            adapter.DEDUPLICATE_NIM_EVIDENCE = previous

        self.assertIn("$canonical_evidence_objects", prepared)
        self.assertIn("$evidence_reference_format", prepared)

    def test_all_references_reconstruct_exact_original_packet(self):
        original = self.make_packet()
        compacted = adapter.compact_evidence_packet(original)
        restored = adapter.resolve_evidence_references(compacted)
        expected = copy.deepcopy(original)
        expected["screenshots_sent_to_nim"] = False
        expected["image_payloads_sent_to_nim"] = False
        expected["capture_view_inventory"] = list(original["views"])
        self.assertEqual(restored, expected)
        self.assertEqual(list(restored["views"]), list(original["views"]))
        self.assertEqual(len(restored["views"]), 12)
        self.assertEqual(restored["datedness_evidence"], original["datedness_evidence"])

    def test_every_duplicate_occurrence_including_first_is_a_reference(self):
        original = self.make_packet()
        compacted = adapter.compact_evidence_packet(original)
        refs = []
        def walk(value):
            if isinstance(value, dict):
                if "$evidence_ref" in value:
                    refs.append(value)
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(compacted)
        matching = [ref for ref in refs if ref["$canonical_path"].endswith(".ocr")]
        self.assertEqual(len(matching), 2)
        self.assertEqual({ref["$occurrence_path"] for ref in matching}, {
            "$.views.desktop_top.ocr", "$.views.desktop_mid.ocr"
        })
        self.assertEqual(matching[0]["$sha256"], matching[1]["$sha256"])

    def test_registry_does_not_duplicate_nested_parent_and_child_structures(self):
        shared_child = {"payload": "A repeated child structure with enough content to qualify." * 8}
        shared_parent = {"child": shared_child, "metadata": "same parent"}
        packet = {"left": shared_parent, "right": copy.deepcopy(shared_parent),
                  "outside": copy.deepcopy(shared_child)}
        compacted = adapter.compact_evidence_packet(packet)
        registry = compacted["$canonical_evidence_objects"]
        self.assertEqual(len(registry), 1)
        only_record = next(iter(registry.values()))
        self.assertEqual(only_record["value"], shared_parent)
        self.assertEqual(adapter.resolve_evidence_references(compacted)["left"], shared_parent)
        self.assertEqual(adapter.resolve_evidence_references(compacted)["right"], shared_parent)
        self.assertEqual(adapter.resolve_evidence_references(compacted)["outside"], shared_child)

    def test_deduplicated_serialization_is_smaller_when_repeated_structures_exist(self):
        repeated = {"ocr_text": "A long repeated OCR passage. " * 80,
                    "words": [{"text": "Contact", "box_px": [10, 20, 50, 12]}] * 20}
        packet = {"views": {"desktop_top": {"ocr": copy.deepcopy(repeated)},
                            "desktop_mid": {"ocr": copy.deepcopy(repeated)}},
                  "unique_evidence": "This unique evidence must remain present."}
        compacted = adapter.compact_evidence_packet(packet)
        original_size = len(__import__("json").dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        compacted_size = len(__import__("json").dumps(compacted, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.assertLess(compacted_size, original_size)
        self.assertEqual(adapter.resolve_evidence_references(compacted)["unique_evidence"],
                         packet["unique_evidence"])

    def test_references_keep_canonical_and_occurrence_source_locations(self):
        compacted = adapter.compact_evidence_packet(self.make_packet())
        references = []
        def walk(value):
            if isinstance(value, dict):
                if "$evidence_ref" in value:
                    references.append(value)
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(compacted)
        self.assertTrue(references)
        for reference in references:
            self.assertTrue(reference["$occurrence_path"].startswith("$."))
            record = compacted["$canonical_evidence_objects"][reference["$evidence_ref"]]
            self.assertTrue(record["canonical_path"].startswith("$."))
            self.assertEqual(reference["$canonical_path"], record["canonical_path"])
            self.assertEqual(len(record["sha256"]), 64)
            self.assertEqual(reference["$sha256"], record["sha256"])

    def test_oversized_repeated_objects_remain_inline_for_batch_local_resolution(self):
        repeated = {"large_text": "captured evidence " * 900}
        packet = {"left": copy.deepcopy(repeated), "right": copy.deepcopy(repeated)}
        compacted = adapter.compact_evidence_packet(packet)
        self.assertEqual(compacted["$canonical_evidence_objects"], {})
        self.assertEqual(compacted["left"], repeated)
        self.assertEqual(compacted["right"], repeated)
        self.assertEqual(adapter.resolve_evidence_references(compacted)["left"], repeated)

    def test_factor_evidence_bridge_resolves_when_top_level_copy_is_deduplicated(self):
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
        self.assertIn("$evidence_ref", compacted["factor_evidence_bridge"])
        restored = adapter.resolve_evidence_references(compacted)
        self.assertEqual(restored["factor_evidence_bridge"], bridge)
        serialized_packet = __import__("json").dumps(compacted, ensure_ascii=False, separators=(",", ":"))
        serialized_bridge = __import__("json").dumps(bridge, ensure_ascii=False, separators=(",", ":"))
        self.assertIn(serialized_bridge, serialized_packet)

    def test_missing_canonical_bridge_reference_fails_closed(self):
        packet = {"factor_evidence_bridge": {"$evidence_ref": "ev_missing"},
                  "$canonical_evidence_objects": {}}
        with self.assertRaisesRegex(ValueError, "Unresolved canonical evidence reference"):
            adapter.resolve_evidence_references(packet)

    def test_field_size_audit_reports_exact_repeats_without_mutating_packet(self):
        packet = self.make_packet()
        before = copy.deepcopy(packet)
        report = adapter.evidence_size_audit(packet)
        self.assertEqual(packet, before)
        self.assertIn("total_characters", report)
        self.assertIn("total_utf8_bytes", report)
        self.assertGreater(report["total_characters"], 0)
        self.assertGreater(report["total_utf8_bytes"], 0)
        self.assertIn("views", report["top_level_fields"])
        self.assertGreater(report["exact_repeat_count"], 0)
        self.assertGreater(report["exact_repeat_characters"], 0)


if __name__ == "__main__":
    unittest.main()

# CI validation checkpoint for the factor-evidence bridge regression.
