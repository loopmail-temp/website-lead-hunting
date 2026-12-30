from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from nim_batch_reference_contract import (
    ReferenceContractError,
    build_batch_reference_contract,
    resolve_batch_references,
)


class BatchReferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.batch = {
            "batch_index": 3,
            "atoms": [
                {"path": ["views", "desktop_top", "ocr_text"], "value": "Welcome"},
                {"path": ["views", "mobile_top", "ocr_words", 0], "value": {"text": "Home"}},
            ],
        }
        self.questions = {
            "layout": [
                {"id": "modern_layout", "question": "Is the layout modern?"},
                {"id": "responsive", "question": "Is it responsive?"},
            ]
        }
        self.model_batch, self.source_map, self.cue_map, self.model_questions = (
            build_batch_reference_contract(self.batch, self.questions)
        )

    def test_valid_references_resolve_to_exact_canonical_ids_and_paths(self):
        resolved = resolve_batch_references({
            "observations": [{
                "cue_ref": "c003_r_000",
                "source_ref": "s003_r_001",
                "observation": "The mobile navigation is visible.",
            }]
        }, self.source_map, self.cue_map)
        self.assertEqual(resolved["observations"][0]["cue_id"], self.cue_map["c003_r_000"])
        self.assertEqual(
            resolved["observations"][0]["source_path"],
            ["views", "mobile_top", "ocr_words", 0],
        )

    def test_model_batch_uses_compact_refs_and_hides_canonical_paths(self):
        self.assertEqual(self.model_batch["atoms"][0]["source_ref"], "s003_r_000")
        self.assertNotIn("path", self.model_batch["atoms"][0])
        self.assertEqual(self.model_questions["layout"][0]["cue_ref"], "c003_r_000")
        self.assertNotIn("id", self.model_questions["layout"][0])

    def test_invented_source_reference_is_rejected(self):
        with self.assertRaises(ReferenceContractError) as caught:
            resolve_batch_references({
                "observations": [{
                    "cue_ref": "c003_r_000", "source_ref": "s9999",
                    "observation": "Unsupported cross-reference.",
                }]
            }, self.source_map, self.cue_map)
        self.assertEqual(caught.exception.retry_reason, "source_path not grounded in this batch")
        self.assertEqual(caught.exception.audit_record["returned_source_ref"], "s9999")

    def test_cross_batch_reference_is_rejected(self):
        _, other_source_map, other_cue_map, _ = build_batch_reference_contract({
            "batch_index": 4,
            "atoms": [{"path": ["views", "desktop_bottom", "ocr_text"], "value": "Footer"}],
        }, self.questions)
        foreign_source_ref = next(iter(other_source_map))
        # Batch scope is embedded in the token, so a reference from another
        # partition cannot resolve in the current partition.
        current_only_map = {"s003_r_000": self.source_map["s003_r_000"]}
        with self.assertRaises(ReferenceContractError):
            resolve_batch_references({
                "observations": [{
                    "cue_ref": next(iter(self.cue_map)),
                    "source_ref": foreign_source_ref,
                    "observation": "Foreign batch evidence.",
                }]
            }, current_only_map, self.cue_map)
        self.assertNotEqual(other_source_map[foreign_source_ref], current_only_map["s003_r_000"])

    def test_missing_source_or_cue_reference_is_rejected(self):
        for observation in (
            {"cue_ref": "c003_r_000", "observation": "Missing source reference."},
            {"source_ref": "s003_r_000", "observation": "Missing cue reference."},
        ):
            with self.subTest(observation=observation):
                with self.assertRaises(ReferenceContractError):
                    resolve_batch_references(
                        {"observations": [observation]}, self.source_map, self.cue_map
                    )

    def test_unknown_cue_reference_is_rejected(self):
        with self.assertRaises(ReferenceContractError) as caught:
            resolve_batch_references({
                "observations": [{
                    "cue_ref": "c9999", "source_ref": "s003_r_000",
                    "observation": "Invented cue.",
                }]
            }, self.source_map, self.cue_map)
        self.assertEqual(caught.exception.retry_reason, "unknown_cue_id")

    def test_known_canonical_cue_id_is_accepted_when_model_omits_opaque_alias(self):
        canonical_id = self.cue_map["c003_r_000"]
        resolved = resolve_batch_references({
            "observations": [{
                "cue_ref": canonical_id,
                "source_ref": "s003_r_000",
                "observation": "The header navigation is visible.",
            }]
        }, self.source_map, self.cue_map)
        self.assertEqual(resolved["observations"][0]["cue_id"], canonical_id)
        self.assertEqual(
            resolved["observations"][0]["source_path"],
            ["views", "desktop_top", "ocr_text"],
        )

    def test_empty_observations_is_valid_when_no_evidence_supports_a_cue(self):
        self.assertEqual(
            resolve_batch_references({"observations": []}, self.source_map, self.cue_map),
            {"observations": []},
        )


if __name__ == "__main__":
    unittest.main()
