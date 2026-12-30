from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from nim_cue_partitioning import (
    project_packet_for_cues, questions_for_batch, source_path_matches_pattern,
)
from nim_prompt_preflight import repack_batches_by_exact_prompt_tokens
from nim_token_aware_pipeline import analyze_with_observation_splitting


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        rendered = "\n".join(item["content"] for item in messages)
        return list(range(max(1, len(rendered) // 5))) if tokenize else rendered


class CuePartitioningTests(unittest.TestCase):
    def test_path_match_supports_wildcards_and_compact_parent_atoms(self):
        self.assertTrue(source_path_matches_pattern(
            ["browser_dom_ground_truth", "mobile"],
            "browser_dom_ground_truth.*.headings"))
        self.assertTrue(source_path_matches_pattern(
            ["views", "mobile_top", "ocr_text"], "views.mobile_top.ocr_text"))
        self.assertFalse(source_path_matches_pattern(
            ["views", "desktop_top", "ocr_text"], "views.mobile_top.ocr_text"))

    def test_only_cues_relevant_to_batch_paths_are_included(self):
        questions = {
            "readability": [
                {"id": "small_body_text", "question": "Check body text."},
                {"id": "low_contrast_text", "question": "Check contrast."},
            ],
            "layout_mobile": [
                {"id": "mobile_horizontal_clipping", "question": "Check clipping."},
            ],
        }
        groups = {"readability": ("readability", []), "layout_mobile": ("layout_mobile", [])}
        mappings = {
            ("readability", "small_body_text"): ([], ["views.mobile_top.ocr_text"]),
            ("readability", "low_contrast_text"): ([], ["browser_dom_ground_truth.*.text_blocks"]),
            ("layout_mobile", "mobile_horizontal_clipping"): ([], ["mobile_layout_geometry.mobile"]),
        }
        batch = {"atoms": [
            {"path": ["views", "mobile_top", "ocr_text"], "value": "visible text"},
            {"path": ["browser_dom_ground_truth", "mobile", "text_blocks"], "value": []},
        ]}
        scoped = questions_for_batch(batch, questions, groups, lambda g, c: mappings[(g, c)])
        self.assertEqual([item["id"] for entries in scoped.values() for item in entries],
                         ["small_body_text", "low_contrast_text"])
        self.assertNotIn("layout_mobile", scoped)

    def test_cue_projection_removes_unmapped_fields_but_keeps_visible_and_dom_evidence(self):
        packet = {
            "candidate_id": "fixture",
            "views": {
                "desktop_top": {
                    "ocr_text": "Visible heading",
                    "ocr_words": [{"text": "Visible"}],
                    "typography": {"font": "irrelevant"},
                }
            },
            "browser_dom_ground_truth": {
                "desktop": {
                    "text_blocks": [{"text": "Visible heading", "visibility": "rendered"}],
                    "scripts": [{"src": "irrelevant.js"}],
                }
            },
            "transport_health": {"status": "healthy"},
            "optional_measurement": None,
        }
        groups = {"readability": ("readability", ["visible_text"])}
        projected, audit = project_packet_for_cues(
            packet, groups, lambda group, cue: (
                [], ["views.desktop_top.ocr_text",
                     "browser_dom_ground_truth.desktop.text_blocks",
                     "optional_measurement"]
            )
        )
        self.assertEqual(projected["views"]["desktop_top"], {"ocr_text": "Visible heading"})
        self.assertEqual(
            projected["browser_dom_ground_truth"]["desktop"],
            {"text_blocks": [{"text": "Visible heading", "visibility": "rendered"}]},
        )
        self.assertEqual(projected["transport_health"], {"status": "healthy"})
        self.assertIsNone(projected["optional_measurement"])
        self.assertEqual(packet["views"]["desktop_top"]["typography"], {"font": "irrelevant"})
        self.assertTrue(audit["original_evidence_retained_in_audit"])
        self.assertTrue(audit["omitted_path_count"] > 0)

    def test_unmapped_freshness_cues_are_excluded_but_interactions_use_explicit_paths(self):
        questions = {
            "design_freshness_desktop": [
                {"id": "promo_overlay_desktop", "question": "Check desktop promotion."},
            ],
            "interactions": [
                {"id": "non_functional_buttons", "question": "Check button outcomes."},
            ],
        }
        batch = {"atoms": [
            {"path": ["views", "desktop_top", "ocr_text"], "value": "SAVE NOW"},
            {"path": ["factor_evidence", "interaction_functional_audit", "viewports"], "value": {}},
        ]}
        def paths_for(group, cue):
            return ([], [])
        scoped = questions_for_batch(batch, questions, {}, paths_for)
        self.assertNotIn("design_freshness_desktop", scoped)
        self.assertEqual([x["id"] for x in scoped["interactions"]],
                         ["non_functional_buttons"])

    def test_repacking_obeys_atom_ceiling_and_preserves_every_atom(self):
        atoms = [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                 for i in range(5)]
        base = [{"batch_index": 0, "batch_count": 1, "source_packet_sha256": "a" * 64,
                 "atoms": atoms}]
        batches = repack_batches_by_exact_prompt_tokens(
            base, tokenizer=_FakeTokenizer(), questions={}, max_prompt_tokens=1000,
            batch_prompt_builder=lambda batch, questions: json.dumps(batch["atoms"]),
            messages_builder=lambda prompt: [{"role": "user", "content": prompt}],
            batch_questions_fn=lambda batch, questions: {}, max_atoms=2)
        self.assertEqual([len(x["atoms"]) for x in batches], [2, 2, 1])
        self.assertEqual([atom for x in batches for atom in x["atoms"]], atoms)

    def test_dependency_groups_are_never_split(self):
        atoms = [{"path": ["$canonical_evidence_objects", "ev", str(i)],
                  "dependency_group": "ev", "value": i} for i in range(3)]
        base = [{"batch_index": 0, "batch_count": 1, "source_packet_sha256": "b" * 64,
                 "atoms": atoms}]
        kwargs = dict(
            tokenizer=_FakeTokenizer(), questions={}, max_prompt_tokens=1000,
            batch_prompt_builder=lambda batch, questions: json.dumps(batch["atoms"]),
            messages_builder=lambda prompt: [{"role": "user", "content": prompt}],
            batch_questions_fn=lambda batch, questions: {})
        batches = repack_batches_by_exact_prompt_tokens(base, max_atoms=3, **kwargs)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0]["atoms"], atoms)
        with self.assertRaisesRegex(ValueError, "dependency group"):
            repack_batches_by_exact_prompt_tokens(base, max_atoms=2, **kwargs)

    def test_schema_invalid_response_retries_as_smaller_lossless_partitions(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "a" * 64,
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        calls = []
        def analyze(part):
            calls.append(len(part["atoms"]))
            if len(part["atoms"]) > 1:
                raise ValueError("evidence_response_schema_invalid: top-level list")
            atom = part["atoms"][0]
            return {"observations": [{
                "cue_id": "hero_presence", "source_path": atom["path"],
                "observation": f"Grounded fact {atom['value']}.",
            }]}
        result = analyze_with_observation_splitting(
            batch, analyze, expected_cue_ids=["hero_presence"], max_split_depth=6)
        self.assertEqual(calls, [4, 2, 1, 1, 2, 1, 1])
        self.assertEqual(len(result["observations"]), 4)
        self.assertEqual([x["source_path"] for x in result["observations"]],
                         [x["path"] for x in batch["atoms"]])

    def test_schema_retry_is_bounded(self):
        batch = {
            "batch_index": 0, "batch_count": 1, "source_packet_sha256": "b" * 64,
            "sub_batch_path": [0, 0],
            "atoms": [{"path": ["views", "desktop_top", "ocr", str(i)], "value": i}
                      for i in range(4)],
        }
        calls = []
        def analyze(_part):
            calls.append(1)
            raise ValueError("evidence_response_schema_invalid: cue-keyed output")
        with self.assertRaisesRegex(ValueError, "evidence_response_schema_invalid"):
            analyze_with_observation_splitting(
                batch, analyze, expected_cue_ids=["hero_presence"], max_split_depth=2)
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
