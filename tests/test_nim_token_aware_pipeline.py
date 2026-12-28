from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nim_token_aware_pipeline import (
    build_synthesis_payload, estimate_tokens, normalize_json_packet, packet_sha256,
    partition_evidence_packet, reconstruct_evidence_packet,
    run_multicall_pipeline, validate_synthesis_result,
)


class TokenAwarePipelineTests(unittest.TestCase):
    def fixture(self):
        return {
            "candidate_id": "creative-stone",
            "views": {
                "desktop_top": {"ocr": "HEADER " * 500, "words": [{"text": "Home", "x": 1}]},
                "desktop_mid": {"ocr": "MID unique evidence " * 400},
                "desktop_lower": {"ocr": "LOWER unique evidence " * 300},
                "desktop_bottom": {"ocr": "FOOTER unique evidence " * 300},
                "mobile_top": {"ocr": "MOBILE HEADER " * 400},
                "mobile_mid": {"ocr": "MOBILE MID " * 400},
                "mobile_lower": {"ocr": "MOBILE LOWER " * 400},
                "mobile_bottom": {"ocr": "MOBILE FOOTER " * 400},
                "desktop_scroll_sequence": {"positions": [0, 900, 1800]},
                "mobile_scroll_sequence": {"positions": [0, 700, 1400]},
                "desktop_bottom_text_detail": {"ocr": "small footer " * 100},
                "mobile_bottom_text_detail": {"ocr": "small mobile footer " * 100},
            },
            "browser_dom_ground_truth": {
                "desktop": {"headings": ["Home", "Projects"], "links": [{"text": "Contact"}]},
                "mobile": {"headings": ["Home", "Projects"], "links": [{"text": "Contact"}]},
            },
            "factor_evidence_bridge": {"schema_version": "factor-evidence-bridge-v1",
                                       "hero": {"caption": "Stone patio"}}
        }

    def test_oversized_canonical_dependency_group_splits_losslessly(self):
        packet = {
            "views": {
                "desktop_top": {"$evidence_ref": "ev_shared", "$occurrence_path": "$.views.desktop_top"},
                "desktop_mid": {"$evidence_ref": "ev_shared", "$occurrence_path": "$.views.desktop_mid"},
                "mobile_top": {"ocr_text": "independent evidence " * 600},
            },
            "$canonical_evidence_objects": {
                "ev_shared": {"canonical_path": "$.views.desktop_top",
                              "sha256": "a" * 64,
                              "value": {"ocr_text": "shared canonical OCR " * 2400}}
            },
        }
        batches = partition_evidence_packet(packet, max_tokens=12000, reserved_tokens=2000)
        shared_batches = [
            batch for batch in batches
            if "ev_shared" in batch["dependency_groups"]
        ]
        self.assertGreater(len(shared_batches), 1)
        self.assertTrue(all(batch["estimated_prompt_tokens"] <= 12000 for batch in batches))
        self.assertEqual(reconstruct_evidence_packet(batches), packet)
        self.assertEqual(packet_sha256(reconstruct_evidence_packet(batches)), packet_sha256(packet))

        # Both references and canonical value fragments retain the same dependency ID.
        ref_atoms = [
            atom for batch in batches for atom in batch["atoms"]
            if atom["path"] in (["views", "desktop_top"], ["views", "desktop_mid"])
        ]
        self.assertEqual(len(ref_atoms), 2)
        self.assertTrue(all(atom["dependency_group"] == "ev_shared" for atom in ref_atoms))
        canonical_atoms = [
            atom for batch in batches for atom in batch["atoms"]
            if atom.get("dependency_group") == "ev_shared"
            and atom["path"][:2] == ["$canonical_evidence_objects", "ev_shared"]
        ]
        self.assertGreater(len(canonical_atoms), 2)
        self.assertTrue(all("ev_shared" in batch["dependency_groups"] for batch in shared_batches))

    def test_captured_factor_evidence_bridge_aliases_split_and_reconstruct_losslessly(self):
        # Mirrors the captured Creative Stone bridge structure: nested viewport
        # observations, long OCR strings, service-context term arrays, and scoring
        # evidence. The production packet carries this bridge at both paths.
        bridge = {
            "schema_version": "factor-evidence-bridge-v1",
            "hero_imagery": {
                "status": "captioned",
                "candidate_count": 13,
                "by_viewport": {
                    "desktop": {
                        "status": "observed",
                        "captions": ["stone patio and pool " * 180],
                        "service_relevance_evidence": {
                            "state": "service_context_alignment_detected",
                            "matched_context_terms": ["stone"],
                            "service_context_terms": [
                                f"captured service context term {i:03d} " * 4
                                for i in range(260)
                            ],
                        },
                        "ocr_text": "CREATIVE CARPENTRY " * 2400,
                    },
                    "mobile": {
                        "status": "observed",
                        "captions": ["mobile hero " * 120],
                    },
                },
            },
            "image_quality": {
                "review_items": [
                    {"source_path": f"local_image_asset_evidence[{i}]", "state": "observed"}
                    for i in range(180)
                ],
            },
            "interactions": {"observations": [{"kind": "navigation", "state": "observed"}] * 80},
            "privacy": {"observations": [{"kind": "policy_link", "state": "present"}]},
            "scoring": {
                "factor_evidence": {
                    "hero": {"evidence_paths": ["views.desktop_top", "hero_visual_evidence"]},
                    "layout": {"evidence_paths": ["views.mobile_top", "mobile_layout_geometry"]},
                },
            },
        }
        packet = {
            "factor_evidence_bridge": copy.deepcopy(bridge),
            "derived_visual_signals": {
                "factor_evidence_bridge": copy.deepcopy(bridge),
            },
            "views": {"desktop_top": {"ocr_text": "independent captured OCR"}},
        }
        batches = partition_evidence_packet(packet, max_tokens=12000, reserved_tokens=2000)
        self.assertGreater(len(batches), 2)
        self.assertTrue(all(batch["estimated_prompt_tokens"] <= 12000 for batch in batches))
        bridge_atoms = [
            atom for batch in batches for atom in batch["atoms"]
            if atom["path"][:1] == ["factor_evidence_bridge"]
            or atom["path"][:2] == ["derived_visual_signals", "factor_evidence_bridge"]
        ]
        self.assertGreater(len(bridge_atoms), 20)
        restored = reconstruct_evidence_packet(batches, source_packet=packet)
        self.assertEqual(restored, packet)
        self.assertEqual(restored["factor_evidence_bridge"],
                         restored["derived_visual_signals"]["factor_evidence_bridge"])
        self.assertEqual(packet_sha256(restored), packet_sha256(packet))

    def test_partition_respects_token_budget_and_reconstructs_exactly(self):
        packet = self.fixture()
        batches = partition_evidence_packet(packet, max_tokens=1800, reserved_tokens=300)
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(batch["estimated_prompt_tokens"] <= 1800 for batch in batches))
        self.assertEqual(reconstruct_evidence_packet(batches), packet)
        self.assertEqual(batches[0]["source_packet_sha256"], packet_sha256(packet))

    def test_every_source_path_is_assigned_once_and_all_twelve_views_survive(self):
        packet = self.fixture()
        batches = partition_evidence_packet(packet, max_tokens=1800, reserved_tokens=300)
        seen = {}
        for batch in batches:
            for atom in batch["atoms"]:
                path = tuple(atom["path"])
                key = (path, atom.get("fragment_index"))
                self.assertNotIn(key, seen)
                seen[key] = batch["batch_index"]
        self.assertEqual(set(packet["views"]), {
            "desktop_top", "desktop_mid", "desktop_lower", "desktop_bottom",
            "mobile_top", "mobile_mid", "mobile_lower", "mobile_bottom",
            "desktop_scroll_sequence", "mobile_scroll_sequence",
            "desktop_bottom_text_detail", "mobile_bottom_text_detail",
        })
        self.assertEqual(set(reconstruct_evidence_packet(batches)["views"]), set(packet["views"]))

    def test_long_string_fragments_reassemble_without_loss_or_overlap(self):
        packet = {"evidence": "0123456789" * 10000, "other": {"unique": "preserve me"}}
        batches = partition_evidence_packet(packet, max_tokens=1000, reserved_tokens=200)
        restored = reconstruct_evidence_packet(batches)
        self.assertEqual(restored, packet)
        fragments = [atom for batch in batches for atom in batch["atoms"]
                     if atom["path"] == ["evidence"]]
        self.assertEqual(len(fragments), fragments[0]["fragment_count"])
        self.assertEqual(sorted(x["fragment_index"] for x in fragments),
                         list(range(fragments[0]["fragment_count"])))

    def test_missing_or_duplicate_batch_is_rejected(self):
        batches = partition_evidence_packet(self.fixture(), max_tokens=1800, reserved_tokens=300)
        with self.assertRaisesRegex(ValueError, "count|sequence"):
            reconstruct_evidence_packet(batches[:-1])
        duplicated = copy.deepcopy(batches)
        duplicated[1]["batch_index"] = duplicated[0]["batch_index"]
        with self.assertRaisesRegex(ValueError, "Duplicate|sequence"):
            reconstruct_evidence_packet(duplicated)

    def test_duplicate_atom_and_overlapping_paths_fail_closed(self):
        batches = partition_evidence_packet({"a": {"b": 1}, "c": 2},
                                            max_tokens=1000, reserved_tokens=200)
        corrupt = copy.deepcopy(batches)
        corrupt[0]["atoms"].append(copy.deepcopy(corrupt[0]["atoms"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate|Overlapping"):
            reconstruct_evidence_packet(corrupt)

    def test_hash_mismatch_reports_exact_source_path_and_values(self):
        packet = {"views": {"desktop_top": {"ocr_text": "original captured text"}}}
        batches = partition_evidence_packet(packet, max_tokens=1200, reserved_tokens=200)
        corrupted = copy.deepcopy(batches)
        atom = next(
            atom for batch in corrupted for atom in batch["atoms"]
            if atom["path"] == ["views", "desktop_top", "ocr_text"]
        )
        atom["value"] = "altered reconstructed text"
        with self.assertRaisesRegex(ValueError, "first_difference") as raised:
            reconstruct_evidence_packet(corrupted, source_packet=packet)
        message = str(raised.exception)
        self.assertIn('"path":["views","desktop_top","ocr_text"]', message)
        self.assertIn("original captured text", message)
        self.assertIn("altered reconstructed text", message)

    def test_batch_observations_are_bounded_deduplicated_and_source_grounded(self):
        from nim_token_aware_pipeline import validate_batch_observations
        batch = {"atoms": [{"path": ["views", "desktop_top", "ocr_text"], "value": "Heading"}]}
        valid = {"observations": [
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "OCR contains the heading."},
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "Duplicate observation."},
        ]}
        result = validate_batch_observations(valid, batch, ["hero_presence"])
        self.assertEqual(len(result["observations"]), 1)
        with self.assertRaisesRegex(ValueError, "output limit"):
            validate_batch_observations({"observations": [valid["observations"][0]] * 17},
                                        batch, ["hero_presence"])
        with self.assertRaisesRegex(ValueError, "unknown cue or source path"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence", "source_path": ["views", "mobile_top"],
                "observation": "Not from this batch.",
            }]}, batch, ["hero_presence"])
        with self.assertRaisesRegex(ValueError, "240 characters"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
                "observation": "x" * 241,
            }]}, batch, ["hero_presence"])

    def test_synthesis_requires_exact_cue_coverage_and_evidence(self):
        ids = ["hero_presence", "mobile_layout"]
        valid = {"cue_answers": {"hero_presence": "yes", "mobile_layout": "not_visible"},
                 "cue_evidence": {"hero_presence": "desktop_top OCR shows the heading.",
                                  "mobile_layout": "No qualifying mobile measurement."}}
        self.assertEqual(validate_synthesis_result(valid, ids)["cue_answers"],
                         valid["cue_answers"])
        incomplete = copy.deepcopy(valid)
        incomplete["cue_answers"].pop("mobile_layout")
        with self.assertRaisesRegex(ValueError, "exactly match"):
            validate_synthesis_result(incomplete, ids)
        missing_note = copy.deepcopy(valid)
        missing_note["cue_evidence"]["hero_presence"] = ""
        with self.assertRaisesRegex(ValueError, "missing evidence"):
            validate_synthesis_result(missing_note, ids)

    def test_multicall_orchestrator_runs_batches_then_one_synthesis(self):
        packet = self.fixture()
        analysis_calls = []
        synthesis_calls = []
        cue_ids = ["hero_presence", "mobile_layout"]

        def analyze(batch):
            analysis_calls.append(batch["batch_index"])
            return {"batch": batch["batch_index"], "source_hash": batch["source_packet_sha256"]}

        def synthesize(payload):
            synthesis_calls.append(payload)
            return {"cue_answers": {"hero_presence": "yes", "mobile_layout": "no"},
                    "cue_evidence": {"hero_presence": "desktop_top OCR heading.",
                                     "mobile_layout": "mobile DOM width measurement."}}

        result = run_multicall_pipeline(packet, analyze, synthesize, cue_ids,
                                        max_tokens=1800, reserved_tokens=300)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(analysis_calls, list(range(result["batch_count"])))
        self.assertEqual(len(synthesis_calls), 1)
        self.assertEqual(set(result["synthesis"]["cue_answers"]), set(cue_ids))
        self.assertEqual(result["source_packet_sha256"], packet_sha256(packet))

    def test_synthesis_cannot_change_scoring_or_emit_score(self):
        with self.assertRaisesRegex(ValueError, "must not return a score"):
            validate_synthesis_result(
                {"cue_answers": {"a": "no"}, "cue_evidence": {"a": "Observed."}, "score": 42},
                ["a"],
            )

    def test_numeric_dictionary_keys_normalize_to_json_transport_strings(self):
        packet = {"views": {"desktop_top": {"typography": {"word_height_distribution": {1: 12, 2: 8, 12: 3}}}}}
        normalized = normalize_json_packet(packet)
        self.assertEqual(set(normalized["views"]["desktop_top"]["typography"]["word_height_distribution"]), {"1", "2", "12"})
        batches = partition_evidence_packet(normalized, max_tokens=1800, reserved_tokens=300)
        self.assertEqual(reconstruct_evidence_packet(batches, source_packet=normalized), normalized)

    def test_captured_word_height_distribution_integer_keys_roundtrip_as_json_strings(self):
        # Browser capture builds histogram bucket keys as integers in memory.
        # The persisted/provider JSON representation necessarily has string keys.
        packet = {
            "views": {
                "desktop_top": {
                    "typography": {
                        "word_height_distribution": {
                            1: 12, 2: 8, 12: 3, 13: 4, 15: 2, 26: 1, 27: 1,
                            28: 1, 29: 1, 37: 1, 4: 6, 5: 5,
                        }
                    }
                }
            }
        }
        transport_packet = normalize_json_packet(packet)
        batches = partition_evidence_packet(packet, max_tokens=1800, reserved_tokens=300)
        restored = reconstruct_evidence_packet(batches, source_packet=transport_packet)
        histogram = restored["views"]["desktop_top"]["typography"]["word_height_distribution"]
        self.assertEqual(histogram, {
            "1": 12, "2": 8, "12": 3, "13": 4, "15": 2, "26": 1, "27": 1,
            "28": 1, "29": 1, "37": 1, "4": 6, "5": 5,
        })
        self.assertEqual(packet_sha256(restored), batches[0]["source_packet_sha256"])
        self.assertEqual(restored, transport_packet)

    def test_token_estimator_is_deterministic_and_conservative(self):
        self.assertGreaterEqual(estimate_tokens("évidence"), len("évidence".encode("utf-8")))
        self.assertEqual(estimate_tokens({"a": 1}), estimate_tokens({"a": 1}))


if __name__ == "__main__":
    unittest.main()

# Runtime integration checkpoint: all tests remain offline and must never trigger NIM.

# Rebuilt runtime source checkpoint; CI compile is required before any NIM call.
