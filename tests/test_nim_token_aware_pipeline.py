from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nim_token_aware_pipeline import (
    build_synthesis_payload, estimate_tokens, evidence_partition_diagnostics,
    normalize_json_packet, packet_sha256, partition_evidence_packet, reconstruct_evidence_packet,
    inline_oversized_canonical_reference_groups,
    assert_lossless_source_reconstruction,
    analyze_with_observation_splitting, run_multicall_pipeline, split_evidence_batch, validate_synthesis_result,
)


class TokenAwarePipelineTests(unittest.TestCase):
    def test_synthesis_preflight_uses_only_each_batches_scoped_cues(self):
        from nim_prompt_preflight import _worst_case_synthesis_payload

        all_cues = [f"cue_{index:02d}" for index in range(40)]
        batches = [
            {
                "batch_index": 0,
                "max_observations": 16,
                "scoped_cue_ids": ["cue_00"],
                "atoms": [
                    {"path": ["views", "desktop_top", "heading"], "value": "Heading"},
                    {"path": ["views", "desktop_mid", "heading"], "value": "Heading"},
                    {"path": ["views", "desktop_bottom", "heading"], "value": "Heading"},
                ],
            },
            {
                "batch_index": 1,
                "max_observations": 16,
                "scoped_cue_ids": ["cue_01", "cue_02"],
                "atoms": [
                    {"path": ["views", "mobile_top", "heading"], "value": "Heading"},
                    {"path": ["views", "mobile_mid", "heading"], "value": "Heading"},
                ],
            },
        ]

        payload = _worst_case_synthesis_payload(batches, all_cues, "a" * 64)

        self.assertEqual(payload["finding_count"], 7)
        self.assertEqual(
            {row[0] for row in payload["batch_results"][0][1]},
            {"cue_00"},
        )
        self.assertEqual(
            {row[0] for row in payload["batch_results"][1][1]},
            {"cue_01", "cue_02"},
        )
        self.assertEqual(payload["batch_count"], 2)

    def test_synthesis_preflight_rejects_unknown_or_duplicate_scoped_cues(self):
        from nim_prompt_preflight import _worst_case_synthesis_payload

        for scoped in (["unknown"], ["cue", "cue"]):
            with self.subTest(scoped=scoped):
                batch = {
                    "batch_index": 0,
                    "max_observations": 16,
                    "scoped_cue_ids": scoped,
                    "atoms": [{"path": ["views", "desktop_top"], "value": "x"}],
                }
                with self.assertRaisesRegex(ValueError, "invalid scoped cue IDs"):
                    _worst_case_synthesis_payload([batch], ["cue"], "b" * 64)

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

    def test_exact_creative_stone_oversized_canonical_group_is_inlined_and_repacked_under_32_atoms(self):
        import json
        from nim_prompt_preflight import repack_batches_by_exact_prompt_tokens

        canonical_id = "ev_434e6abab1921200cfe2d6dd"
        canonical_value = {
            "label": "repeated captured evidence record",
            "measurement": {"visible": True, "viewport": "desktop"},
            "text": "The same directly captured structure.",
        }
        compact_packet = {
            "views": {
                "desktop_top": {
                    "repeated_records": [
                        {
                            "$evidence_ref": canonical_id,
                            "$occurrence_path": f"$.views.desktop_top.repeated_records[{index}]",
                            "$canonical_path": "$.views.desktop_top.source_record",
                            "$sha256": "c" * 64,
                        }
                        for index in range(40)
                    ]
                }
            },
            "$evidence_reference_format": "canonical-evidence-v2",
            "$canonical_evidence_objects": {
                canonical_id: {
                    "canonical_path": "$.views.desktop_top.source_record",
                    "sha256": "c" * 64,
                    "value": canonical_value,
                }
            },
        }
        original_compact = copy.deepcopy(compact_packet)

        inline_packet, audit = inline_oversized_canonical_reference_groups(
            compact_packet, max_atoms=32, max_tokens=12_000, reserved_tokens=1_000
        )

        self.assertEqual(audit["status"], "expanded_inline")
        self.assertEqual(audit["oversized_group_ids"], [canonical_id])
        self.assertEqual(audit["original_group_atom_counts"][canonical_id], 41)
        self.assertEqual(inline_packet["views"]["desktop_top"]["repeated_records"],
                         [canonical_value] * 40)
        self.assertNotIn("$canonical_evidence_objects", inline_packet)
        self.assertFalse(any(
            isinstance(value, dict) and "$evidence_ref" in value
            for value in inline_packet["views"]["desktop_top"]["repeated_records"]
        ))
        self.assertEqual(compact_packet, original_compact)

        base_batches = partition_evidence_packet(
            inline_packet, max_tokens=12_000, reserved_tokens=1_000
        )

        class CharacterTokenizer:
            def apply_chat_template(self, messages, tokenize=False, **_kwargs):
                rendered = "\n".join(message["content"] for message in messages)
                return [0] * max(1, len(rendered) // 4) if tokenize else rendered

        repacked = repack_batches_by_exact_prompt_tokens(
            base_batches,
            tokenizer=CharacterTokenizer(),
            questions={},
            max_prompt_tokens=10_000,
            batch_prompt_builder=lambda batch, _questions: json.dumps(
                batch, ensure_ascii=False, separators=(",", ":")
            ),
            messages_builder=lambda prompt: [{"role": "user", "content": prompt}],
            max_atoms=32,
        )

        self.assertTrue(all(len(batch["atoms"]) <= 32 for batch in repacked))
        self.assertTrue(all(not batch["dependency_groups"] for batch in repacked))
        reconstructed = reconstruct_evidence_packet(
            repacked, source_packet=inline_packet
        )
        self.assertEqual(reconstructed, inline_packet)
        # Inline expansion intentionally changes the partition source. The
        # original compact packet is preserved for audit, but is not the
        # expected reconstruction target after canonical refs are expanded.
        self.assertNotEqual(reconstructed, compact_packet)
        self.assertEqual(packet_sha256(reconstructed), packet_sha256(inline_packet))
        assert_lossless_source_reconstruction(reconstructed, inline_packet)
        with self.assertRaisesRegex(ValueError, "lossless source reconstruction"):
            assert_lossless_source_reconstruction(reconstructed, compact_packet)
        self.assertNotEqual(packet_sha256(reconstructed), packet_sha256(compact_packet))
        self.assertEqual(
            [atom for batch in repacked for atom in batch["atoms"]],
            [atom for batch in base_batches for atom in batch["atoms"]],
        )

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

    def test_small_canonical_reference_and_record_are_in_the_same_batch(self):
        packet = {
            "views": {
                "desktop_top": {
                    "$evidence_ref": "ev_small",
                    "$occurrence_path": "$.views.desktop_top",
                    "$canonical_path": "$.source",
                    "$sha256": "a" * 64,
                }
            },
            "$canonical_evidence_objects": {
                "ev_small": {
                    "canonical_path": "$.source",
                    "sha256": "a" * 64,
                    "value": {"ocr_text": "Canonical source text.", "view": "desktop_top"},
                }
            },
        }
        batches = partition_evidence_packet(packet, max_tokens=12000, reserved_tokens=2000)
        reference_batch = next(
            batch for batch in batches for atom in batch["atoms"]
            if atom["path"] == ["views", "desktop_top"] and
               atom.get("value", {}).get("$evidence_ref") == "ev_small"
        )
        canonical_batch = next(
            batch for batch in batches for atom in batch["atoms"]
            if atom["path"] == ["$canonical_evidence_objects", "ev_small"]
        )
        self.assertEqual(reference_batch["batch_index"], canonical_batch["batch_index"])
        self.assertIn("ev_small", reference_batch["dependency_groups"])
        self.assertEqual(reconstruct_evidence_packet(batches), packet)

    def test_compact_synthesis_payload_represents_every_batch_and_preserves_paths(self):
        paths = [
            ["views", "desktop_top", "ocr_words", 0],
            ["$canonical_evidence_objects", "ev_shared", "value", "ocr_text"],
        ]
        results = [
            {"batch_index": 0, "findings": {"observations": [
                {"cue_id": "hero_presence", "source_path": paths[0],
                 "observation": "A visible heading is present."},
            ]}},
            {"batch_index": 1, "findings": {"observations": [
                {"cue_id": "hero_presence", "source_path": paths[1],
                 "observation": "Canonical OCR record contains the heading."},
            ]}},
            {"batch_index": 2, "findings": {"observations": []}},
        ]
        payload = build_synthesis_payload(results, ["hero_presence"], "b" * 64, expected_batch_count=3)
        self.assertEqual(payload["batch_count"], 3)
        self.assertEqual(payload["finding_count"], 2)
        self.assertEqual(payload["finding_fields"],
                         ["cue_id", "source_path", "observation", "source_kind"])
        self.assertEqual(payload["batch_results"][0][1][0][3], "ocr")
        self.assertEqual(payload["batch_results"][0][1][0][1], paths[0])
        self.assertEqual(payload["batch_results"][1][1][0][1], paths[1])
        self.assertEqual(payload["batch_results"][2], [2, []])

    def test_synthesis_payload_rejects_omitted_or_duplicate_batches(self):
        valid = [
            {"batch_index": 0, "findings": {"observations": []}},
            {"batch_index": 1, "findings": {"observations": []}},
        ]
        with self.assertRaisesRegex(ValueError, "missing, duplicating, or reordering"):
            build_synthesis_payload(valid[:1], ["cue"], "c" * 64, expected_batch_count=2)
        duplicated = copy.deepcopy(valid)
        duplicated[1]["batch_index"] = 0
        with self.assertRaisesRegex(ValueError, "missing, duplicating, or reordering"):
            build_synthesis_payload(duplicated, ["cue"], "c" * 64, expected_batch_count=2)
        malformed = copy.deepcopy(valid)
        malformed[1]["findings"].pop("observations")
        with self.assertRaisesRegex(ValueError, "no valid observations array"):
            build_synthesis_payload(malformed, ["cue"], "c" * 64, expected_batch_count=2)
        too_many = [{
            "batch_index": 0,
            "findings": {"observations": [
                {"cue_id": "cue", "source_path": ["views", "desktop_top", index],
                 "observation": "A bounded factual observation."}
                for index in range(1025)
            ]},
        }]
        with self.assertRaisesRegex(ValueError, "global 1024-finding limit"):
            build_synthesis_payload(too_many, ["cue"], "c" * 64, expected_batch_count=1)

    def test_synthesis_payload_preserves_distinct_fragment_findings_across_batches(self):
        source_path = ["views", "desktop_top", "ocr_text"]
        results = [
            {"batch_index": 0, "findings": {"observations": [{
                "cue_id": "hero_presence", "source_path": source_path,
                "observation": "The first text fragment contains the heading.",
            }]}},
            {"batch_index": 1, "findings": {"observations": [{
                "cue_id": "hero_presence", "source_path": source_path,
                "observation": "The next text fragment contains the call to action.",
            }]}},
        ]
        payload = build_synthesis_payload(results, ["hero_presence"], "d" * 64,
                                          expected_batch_count=2)
        self.assertEqual(payload["batch_count"], 2)
        self.assertEqual(payload["finding_count"], 2)
        self.assertEqual([item[0] for item in payload["batch_results"]], [0, 1])
        self.assertEqual(payload["batch_results"][0][1][0][1], source_path)
        self.assertEqual(payload["batch_results"][1][1][0][1], source_path)

    def test_synthesis_payload_deduplicates_identical_cross_batch_findings(self):
        observation = {"cue_id": "hero_presence",
                       "source_path": ["views", "desktop_top", "ocr_text"],
                       "observation": "OCR contains the heading."}
        results = [
            {"batch_index": 0, "findings": {"observations": [observation]}},
            {"batch_index": 1, "findings": {"observations": [observation]}},
        ]
        payload = build_synthesis_payload(results, ["hero_presence"], "e" * 64,
                                          expected_batch_count=2)
        self.assertEqual(payload["batch_count"], 2)
        self.assertEqual(payload["finding_count"], 1)
        self.assertEqual(payload["batch_results"][1], [1, []])

    def test_partition_diagnostics_report_atom_bytes_and_dependency_groups(self):
        packet = {
            "views": {
                "desktop_top": {
                    "$evidence_ref": "ev_small",
                    "$occurrence_path": "$.views.desktop_top",
                    "$canonical_path": "$.source",
                    "$sha256": "d" * 64,
                }
            },
            "$canonical_evidence_objects": {
                "ev_small": {
                    "canonical_path": "$.source", "sha256": "d" * 64,
                    "value": {"ocr_text": "Canonical text."},
                }
            },
            "unique": {"text": "not grouped"},
        }
        batches = partition_evidence_packet(packet, max_tokens=12000, reserved_tokens=2000)
        audit = evidence_partition_diagnostics(batches)
        self.assertEqual(audit["batch_count"], len(batches))
        self.assertEqual(audit["atom_count"], sum(len(batch["atoms"]) for batch in batches))
        self.assertGreater(audit["serialized_atom_bytes_total"], 0)
        self.assertEqual(audit["dependency_group_count"], 1)
        self.assertGreater(audit["dependency_group_atom_count"], 0)
        self.assertEqual(audit["ungrouped_atom_count"],
                         audit["atom_count"] - audit["dependency_group_atom_count"])
        self.assertEqual(audit["dependency_groups"][0]["dependency_group"], "ev_small")
        self.assertEqual(audit["dependency_groups"][0]["batch_indices"], [0])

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
            if atom["path"] == ["views", "desktop_top"]
        )
        atom["value"]["ocr_text"] = "altered reconstructed text"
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
             "observation": "OCR contains the heading."},
        ]}
        result = validate_batch_observations(valid, batch, ["hero_presence"])
        self.assertEqual(len(result["observations"]), 1)
        overflow = validate_batch_observations(
            {"observations": [dict(valid["observations"][0], observation=f"Finding {i}")
                              for i in range(17)]},
            batch, ["hero_presence"])
        self.assertEqual(len(overflow["observations"]), 16)
        with self.assertRaisesRegex(ValueError, "source_path not grounded"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence", "source_path": ["views", "mobile_top"],
                "observation": "Not from this batch.",
            }]}, batch, ["hero_presence"])
        nested_batch = {"atoms": [{
            "path": ["views", "desktop_top"],
            "value": {"ocr": {"text": "Captured heading"}, "metrics": [10, 20]},
        }]}
        exact_atom_paths = {"observations": [
            {"cue_id": "hero_presence",
             "source_path": ["views", "desktop_top"],
             "observation": "Captured heading appears in nested OCR text."},
            {"cue_id": "mobile_layout",
             "source_path": ["views", "desktop_top"],
             "observation": "Measured value is 20 in nested metrics."},
        ]}
        self.assertEqual(len(validate_batch_observations(
            exact_atom_paths, nested_batch, ["hero_presence", "mobile_layout"]
        )["observations"]), 2)
        with self.assertRaisesRegex(ValueError, "source_path not grounded"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence",
                "source_path": ["views", "desktop_top", "ocr", "text"],
                "observation": "Nested model-authored path is not an atom path.",
            }]}, nested_batch, ["hero_presence"])
        with self.assertRaisesRegex(ValueError, "unknown cue_id"):
            validate_batch_observations({"observations": [{
                "cue_id": "invented_cue", "source_path": ["views", "desktop_top", "ocr"],
                "observation": "Captured."}],}, nested_batch, ["hero_presence"])
        with self.assertRaisesRegex(ValueError, "240 characters"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
                "observation": "x" * 241,
            }]}, batch, ["hero_presence"])
        conflicting = validate_batch_observations({"observations": [
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "The heading is present."},
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "The heading is absent."},
        ]}, batch, ["hero_presence"])
        self.assertEqual(
            [item["observation"] for item in conflicting["observations"]],
            ["The heading is present.", "The heading is absent."],
        )

    def test_batch_observation_canonicalizes_only_unique_stringified_array_indexes(self):
        from nim_token_aware_pipeline import validate_batch_observations
        batch = {"batch_index": 3, "sub_batch_path": [1], "atoms": [
            {"path": ["views", "desktop_top", "ocr_words", 0],
             "fragment_index": 0, "fragment_count": 2, "value": {"text": "Ho"}},
            {"path": ["views", "desktop_top", "ocr_words", 0],
             "fragment_index": 1, "fragment_count": 2, "value": {"text": "me"}},
            {"path": ["views", "desktop_top", "ocr_words", 1], "value": {"text": "Projects"}},
        ]}
        result = validate_batch_observations({"observations": [{
            "cue_id": "hero_presence",
            "source_path": ["views", "desktop_top", "ocr_words", "0"],
            "observation": "The first OCR word is Home.",
        }]}, batch, ["hero_presence"])
        self.assertEqual(result["observations"][0]["source_path"],
                         ["views", "desktop_top", "ocr_words", 0])

    def test_exact_string_object_key_takes_precedence_over_index_coercion(self):
        from nim_token_aware_pipeline import validate_batch_observations
        batch = {"atoms": [
            {"path": ["views", "desktop_top", "items", 0], "value": "array item"},
            {"path": ["views", "desktop_top", "items", "0"], "value": "object key"},
        ]}
        result = validate_batch_observations({"observations": [{
            "cue_id": "hero_presence",
            "source_path": ["views", "desktop_top", "items", "0"],
            "observation": "This is the exact string-keyed object path.",
        }]}, batch, ["hero_presence"])
        self.assertEqual(result["observations"][0]["source_path"],
                         ["views", "desktop_top", "items", "0"])

    def test_oversized_observation_batch_splits_losslessly_and_in_order(self):
        atoms = [
            {"path": ["views", "desktop_top", "ocr", str(i)], "value": f"evidence-{i}"}
            for i in range(5)
        ]
        batch = {
            "schema_version": "nim-multicall-evidence-v1",
            "batch_index": 7,
            "batch_count": 44,
            "source_packet_sha256": "a" * 64,
            "dependency_groups": [],
            "atoms": atoms,
            "max_observations": 16,
        }
        left, right = split_evidence_batch(batch)
        self.assertEqual(left["atoms"] + right["atoms"], atoms)
        self.assertEqual(left["batch_index"], 7)
        self.assertEqual(right["batch_count"], 44)
        self.assertEqual(left["sub_batch_path"], [0])
        self.assertEqual(right["sub_batch_path"], [1])
        left_a, left_b = split_evidence_batch(left)
        self.assertEqual(left_a["atoms"] + left_b["atoms"], left["atoms"])
        self.assertEqual(left_a["sub_batch_path"], [0, 0])
        self.assertEqual(left_b["sub_batch_path"], [0, 1])

    def test_16_observations_are_accepted_without_retry(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "f" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(16)],
        }
        calls = []

        def analyze(part):
            calls.append(len(part["atoms"]))
            return {"observations": [
                {"cue_id": "hero_presence", "source_path": atom["path"],
                 "observation": f"Evidence {atom['value']}."}
                for atom in part["atoms"]
            ]}

        result = analyze_with_observation_splitting(batch, analyze)
        self.assertEqual(calls, [16])
        self.assertEqual(len(result["observations"]), 16)

    def test_17_observations_trigger_split_and_preserve_all_results(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "b" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(17)],
        }
        calls = []

        def analyze(part):
            calls.append(list(part["atoms"]))
            return {"observations": [
                {"cue_id": "hero_presence", "source_path": atom["path"],
                 "observation": f"Evidence {atom['value']}."}
                for atom in part["atoms"]
            ]}

        result = analyze_with_observation_splitting(batch, analyze)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(result["observations"]), 17)
        self.assertEqual(
            [item["source_path"] for item in result["observations"]],
            [atom["path"] for atom in batch["atoms"]],
        )

    def test_recursive_observation_splitting_when_first_children_still_exceed_cap(self):
        batch = {
            "batch_index": 2, "batch_count": 4, "source_packet_sha256": "c" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "mobile_top", "ocr", str(i)], "value": i}
                      for i in range(40)],
        }
        calls = []

        def analyze(part):
            calls.append(len(part["atoms"]))
            return {"observations": [
                {"cue_id": "mobile_layout", "source_path": atom["path"],
                 "observation": f"Mobile evidence {atom['value']}."}
                for atom in part["atoms"]
            ]}

        result = analyze_with_observation_splitting(batch, analyze)
        self.assertEqual(calls.count(40), 1)
        self.assertEqual(calls.count(20), 2)
        self.assertEqual(calls.count(10), 4)
        self.assertEqual(len(result["observations"]), 40)
        self.assertEqual(
            [item["source_path"] for item in result["observations"]],
            [atom["path"] for atom in batch["atoms"]],
        )

    def test_overlong_observation_retries_by_recursive_split_and_preserves_all_atoms(self):
        batch = {
            "batch_index": 5, "batch_count": 9, "source_packet_sha256": "1" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        split_reasons = []

        def analyze(part):
            if len(part["atoms"]) > 1:
                atom = part["atoms"][0]
                return {"observations": [{
                    "cue_id": "hero_presence", "source_path": atom["path"],
                    "observation": "x" * 241,
                }]}
            atom = part["atoms"][0]
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": atom["path"],
                "observation": f"Grounded short evidence {atom['value']}.",
            }]}

        result = analyze_with_observation_splitting(
            batch, analyze, expected_cue_ids=["hero_presence"],
            on_split=lambda original, left, right: split_reasons.append(
                (original.get("split_reason"), len(left["atoms"]), len(right["atoms"]))
            ),
        )
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual([x[0] for x in split_reasons], ["observation_length"] * 3)
        self.assertEqual([x["source_path"] for x in result["observations"]],
                         [x["path"] for x in batch["atoms"]])
        self.assertTrue(all(len(x["observation"]) <= 240 for x in result["observations"]))

    def test_overlong_observation_at_single_atom_boundary_fails_closed(self):
        batch = {
            "batch_index": 1, "batch_count": 1, "source_packet_sha256": "2" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", "0"], "value": "single"}],
        }
        calls = []

        def analyze(part):
            calls.append(1)
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": part["atoms"][0]["path"],
                "observation": "x" * 241,
            }]}

        with self.assertRaisesRegex(ValueError, "exceeds 240 characters"):
            analyze_with_observation_splitting(
                batch, analyze, expected_cue_ids=["hero_presence"]
            )
        self.assertEqual(calls, [1])

    def test_observation_length_validator_never_truncates_rejected_text(self):
        from nim_token_aware_pipeline import validate_batch_observations
        note = "x" * 241
        batch = {"atoms": [{"path": ["views", "desktop_top", "ocr", "0"], "value": "source"}]}
        with self.assertRaisesRegex(ValueError, "exceeds 240 characters"):
            validate_batch_observations({"observations": [{
                "cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr", "0"],
                "observation": note,
            }]}, batch, ["hero_presence"])
        self.assertEqual(len(note), 241)

    def test_unknown_cue_id_retries_by_recursive_split_but_children_remain_strict(self):
        batch = {
            "batch_index": 4, "batch_count": 8, "source_packet_sha256": "f" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        calls = []
        splits = []

        def analyze(part):
            calls.append(len(part["atoms"]))
            if len(part["atoms"]) > 1:
                return {"observations": [{
                    "cue_id": "invented_cue", "source_path": part["atoms"][0]["path"],
                    "observation": "Invalid cue must cause a smaller retry.",
                }]}
            atom = part["atoms"][0]
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": atom["path"],
                "observation": f"Grounded evidence {atom['value']}.",
            }]}

        result = analyze_with_observation_splitting(
            batch, analyze, on_split=lambda original, left, right: splits.append(
                (original.get("split_reason"), len(left["atoms"]), len(right["atoms"]))
            ),
            expected_cue_ids=["hero_presence"],
        )
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual(calls, [4, 2, 1, 1, 2, 1, 1])
        self.assertEqual(splits[0], ("unknown_cue_id", 2, 2))
        self.assertTrue(all(item[0] == "unknown_cue_id" for item in splits))

    def test_invalid_repair_references_retry_by_recursive_batch_split(self):
        batch = {
            "batch_index": 2, "batch_count": 4, "source_packet_sha256": "c" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        calls = []
        splits = []

        def analyze(part):
            calls.append(len(part["atoms"]))
            if len(part["atoms"]) > 1:
                raise ValueError(
                    "evidence_response_schema_invalid: constrained observation repair returned invalid batch-local references."
                )
            atom = part["atoms"][0]
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": atom["path"],
                "observation": "Grounded finding.",
            }]}

        result = analyze_with_observation_splitting(
            batch, analyze,
            on_split=lambda original, left, right: splits.append(original["split_reason"]),
            expected_cue_ids=["hero_presence"],
        )
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual(calls, [4, 2, 1, 1, 2, 1, 1])
        self.assertEqual(splits, ["response_schema_invalid"] * 3)

    def test_unknown_cue_id_on_single_atom_fails_closed(self):
        batch = {
            "batch_index": 1, "batch_count": 1, "source_packet_sha256": "a" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", "0"], "value": "one"}],
        }
        with self.assertRaisesRegex(ValueError, "unknown cue_id"):
            analyze_with_observation_splitting(
                batch, lambda part: {"observations": [{
                    "cue_id": "invented_cue", "source_path": part["atoms"][0]["path"],
                    "observation": "Invalid.",
                }]}, expected_cue_ids=["hero_presence"]
            )

    def test_invalid_cross_batch_source_path_retries_by_recursive_split(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "d" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        calls = []
        splits = []

        def analyze(part):
            calls.append(len(part["atoms"]))
            if len(part["atoms"]) > 1:
                return {"observations": [{
                    "cue_id": "hero_presence",
                    "source_path": ["views", "desktop_bottom", "regional_ocr_text"],
                    "observation": "This citation belongs to another batch.",
                }]}
            atom = part["atoms"][0]
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": atom["path"],
                "observation": f"Grounded child evidence {atom['value']}.",
            }]}

        result = analyze_with_observation_splitting(
            batch, analyze,
            on_split=lambda original, left, right: splits.append(
                (original.get("split_reason"), len(left["atoms"]), len(right["atoms"]))
            ),
            expected_cue_ids=["hero_presence"],
        )
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual(calls, [4, 2, 1, 1, 2, 1, 1])
        self.assertEqual(splits[0], ("source_path_grounding", 2, 2))
        self.assertTrue(all(item[0] == "source_path_grounding" for item in splits))

    def test_invalid_source_path_on_single_atom_fails_closed_without_retry(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "e" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", "0"], "value": "one"}],
        }
        calls = []

        def analyze(_part):
            calls.append(1)
            return {"observations": [{
                "cue_id": "hero_presence",
                "source_path": ["views", "desktop_bottom", "regional_ocr_text"],
                "observation": "Invalid cross-batch citation.",
            }]}

        with self.assertRaisesRegex(ValueError, "source_path not grounded"):
            analyze_with_observation_splitting(
                batch, analyze, expected_cue_ids=["hero_presence"]
            )
        self.assertEqual(len(calls), 1)

    def test_conflicting_duplicate_observations_across_split_children_fail_closed(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "e" * 64,
            "dependency_groups": [],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(17)],
        }

        def analyze(part):
            if len(part["atoms"]) > 16:
                return {"observations": [
                    {"cue_id": "hero_presence", "source_path": atom["path"],
                     "observation": f"Overflow {i}."}
                    for i, atom in enumerate(part["atoms"][:17])
                ]}
            return {"observations": [{
                "cue_id": "hero_presence",
                "source_path": ["views", "desktop_top", "ocr", "shared"],
                "observation": "Left." if part["atoms"][0]["value"] == 0 else "Right.",
            }]}

        result = analyze_with_observation_splitting(batch, analyze)
        self.assertEqual([item["observation"] for item in result["observations"]],
                         ["Left.", "Right."])

    def test_single_atom_observation_overflow_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "below one atom"):
            split_evidence_batch({
                "atoms": [{"path": ["views", "desktop_top"], "value": "one atom"}]
            })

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
            return {"observations": [{
                "cue_id": "hero_presence",
                "source_path": batch["atoms"][0]["path"],
                "observation": f"Batch {batch['batch_index']} contains captured evidence.",
            }]}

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



    def test_evidence_source_classification_and_property_specific_precedence(self):
        from nim_token_aware_pipeline import (
            classify_evidence_source, classify_cue_property,
            evidence_precedence_for_cue,
        )
        self.assertEqual(classify_evidence_source(["views", "desktop_top", "ocr_text"]), "ocr")
        self.assertEqual(classify_evidence_source(["browser_dom_ground_truth", "desktop", "links"]), "dom_measurement")
        self.assertEqual(classify_evidence_source(["interaction_functional_audit", "desktop"]), "functional_interaction")
        self.assertEqual(classify_cue_property("hero_business_relevance_mismatch"), "hero_semantics")
        self.assertEqual(classify_cue_property("low_contrast_text"), "visible_text_readability")
        self.assertEqual(evidence_precedence_for_cue("navigation_menu_confusion")[:3],
                         ["functional_interaction", "dom_measurement", "ocr"])
        self.assertEqual(evidence_precedence_for_cue("low_contrast_text")[:3],
                         ["ocr", "dom_measurement", "cv_measurement"])

    def test_conflicting_same_path_observations_are_preserved_not_arbitrarily_ranked(self):
        from nim_token_aware_pipeline import validate_batch_observations
        batch = {"atoms": [
            {"path": ["views", "desktop_top", "ocr_text"], "value": "heading shown"},
            {"path": ["views", "desktop_top", "ocr_text"], "value": "heading shown"},
        ]}
        result = validate_batch_observations({"observations": [
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "The heading is visible."},
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "The heading is not visible."},
            {"cue_id": "hero_presence", "source_path": ["views", "desktop_top", "ocr_text"],
             "observation": "The heading is visible."},
        ]}, batch, ["hero_presence"])
        self.assertEqual([x["observation"] for x in result["observations"]],
                         ["The heading is visible.", "The heading is not visible."])

    def test_synthesis_payload_keeps_conflicts_and_adds_local_source_provenance(self):
        result = build_synthesis_payload(
            [{"batch_index": 0, "findings": {"observations": [
                {"cue_id": "low_contrast_text", "source_path": ["views", "desktop_top", "ocr_text"],
                 "observation": "Text appears light."},
                {"cue_id": "low_contrast_text", "source_path": ["views", "desktop_top", "ocr_text"],
                 "observation": "Text appears dark."},
            ]}}],
            ["low_contrast_text"], "a" * 64, 1,
        )
        self.assertEqual(result["finding_count"], 2)
        self.assertEqual(result["finding_fields"],
                         ["cue_id", "source_path", "observation", "source_kind"])
        self.assertEqual(result["batch_results"][0][1][0][3], "ocr")
        self.assertEqual(result["cue_property_classes"]["low_contrast_text"], "visible_text_readability")
        self.assertEqual(result["source_precedence_policy"]["visible_text_readability"][0], "ocr")

    def test_unknown_cue_and_ungrounded_paths_remain_rejected(self):
        from nim_token_aware_pipeline import validate_batch_observations
        batch = {"atoms": [{"path": ["views", "desktop_top", "ocr_text"], "value": "x"}]}
        with self.assertRaisesRegex(ValueError, "unknown cue_id"):
            validate_batch_observations({"observations": [{
                "cue_id": "invented_cue", "source_path": ["views", "desktop_top", "ocr_text"],
                "observation": "Invented.",
            }]}, batch, ["low_contrast_text"])
        with self.assertRaisesRegex(ValueError, "source_path not grounded"):
            validate_batch_observations({"observations": [{
                "cue_id": "low_contrast_text", "source_path": ["views", "mobile_bottom", "ocr_text"],
                "observation": "Cross-batch.",
            }]}, batch, ["low_contrast_text"])

if __name__ == "__main__":
    unittest.main()

# Runtime integration checkpoint: all tests remain offline and must never trigger NIM.

# Rebuilt runtime source checkpoint; CI compile is required before any NIM call.


class EvidenceAtomUsageTests(unittest.TestCase):
    def test_atom_usage_report_distinguishes_cue_mapped_and_context_atoms(self):
        from nim_cue_partitioning import evidence_atom_usage_report

        questions = {"readability": [
            {"id": "small_body_text", "question": "Is body text too small?"},
            {"id": "dense_paragraphs", "question": "Are paragraphs dense?"},
        ]}
        cue_groups = {"readability": ("readability", ["small_body_text", "dense_paragraphs"])}

        def paths_for(_group, cue_id):
            if cue_id == "small_body_text":
                return (["views.desktop_top.typography"], ["views.desktop_top.typography"])
            return (["views.desktop_mid.ocr_text"], ["views.desktop_mid.ocr_text"])

        batches = [{
            "batch_index": 0,
            "atoms": [
                {"path": ["views", "desktop_top", "typography", "median_font_px"], "value": 12},
                {"path": ["views", "desktop_mid", "ocr_text"], "value": "dense copy"},
                {"path": ["transport_health", "status"], "value": "healthy"},
            ],
        }]
        report = evidence_atom_usage_report(batches, questions, cue_groups, paths_for)
        self.assertEqual(report["transmitted_atom_count"], 3)
        self.assertEqual(report["cue_mapped_atom_count"], 2)
        self.assertEqual(report["context_only_or_unmapped_atom_count"], 1)
        self.assertEqual(report["cue_atom_counts"], {
            "dense_paragraphs": 1,
            "small_body_text": 1,
        })
        self.assertEqual(
            report["atom_rows"][2]["classification"],
            "context_only_or_unmapped",
        )
