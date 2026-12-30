import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nim_json_recovery import sanitize_json_response, extract_valid_json


def accepts_object(value):
    return isinstance(value, dict) and isinstance(value.get("answers"), dict)


class JsonRecoveryTests(unittest.TestCase):
    def test_strips_markdown_fences_and_surrounding_prose(self):
        result = sanitize_json_response('Result follows:\n```json\n{"answers":{"a":"yes"}}\n```', accepts_object)
        self.assertEqual(result["status"], "recovered")
        self.assertEqual(result["value"], {"answers": {"a": "yes"}})

    def test_removes_trailing_commas_without_changing_values(self):
        result = sanitize_json_response('{"answers":{"a":"yes",},}', accepts_object)
        self.assertEqual(result["status"], "recovered")
        self.assertEqual(result["method"], "trailing_comma_removal")
        self.assertEqual(result["value"]["answers"]["a"], "yes")

    def test_truncated_json_is_not_synthetically_closed(self):
        result = sanitize_json_response('{"answers":{"a":"yes"', accepts_object)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["method"], "requires_model_repair")

    def test_missing_required_shape_is_not_accepted(self):
        result = sanitize_json_response('{"other":"value"}', accepts_object)
        self.assertEqual(result["status"], "failed")

    def test_multiple_json_objects_are_ambiguous(self):
        result = sanitize_json_response('{"answers":{}} then {"answers":{"a":"no"}}', accepts_object)
        self.assertEqual(result["status"], "failed")

    def test_extract_valid_json_rejects_multiple_matches(self):
        self.assertIsNone(extract_valid_json('{"answers":{}} {"answers":{"a":"yes"}}', accepts_object))

    def test_accepts_one_complete_valid_object_followed_by_harmless_prose(self):
        result = sanitize_json_response('{"answers":{"a":"yes"}} trailing explanation', accepts_object)
        self.assertEqual(result["status"], "recovered")
        self.assertEqual(result["value"], {"answers": {"a": "yes"}})

    def test_rejects_when_first_object_fails_and_later_object_passes(self):
        raw = '{"other":"not the answer"} then {"answers":{"a":"yes"}}'
        result = sanitize_json_response(raw, accepts_object)
        self.assertEqual(result["status"], "failed")

    def test_trailing_content_diagnostics_report_candidate_ambiguity_without_values(self):
        from nim_json_recovery import diagnose_json_response
        raw = '{"other":"x"} then {"answers":{"a":"yes"}}'
        result = diagnose_json_response(raw, accepts_object)
        self.assertEqual(result["json_error"]["type"], "TrailingContent")
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual(result["valid_candidate_count"], 1)
        self.assertEqual([item["predicate_passed"] for item in result["candidate_ranges"]],
                         [False, True])
        self.assertNotIn("answers", str(result))

    def test_recovers_only_complete_top_level_members_from_truncated_object(self):
        raw = '{"answers":{"a":"yes"},"evidence":{"a":"DOM: visible in desktop_top."}'
        result = sanitize_json_response(raw, lambda value: accepts_object(value) and isinstance(value.get("evidence"), dict))
        self.assertEqual(result["status"], "recovered")
        self.assertEqual(result["method"], "complete_members_before_truncation")
        self.assertTrue(result["partial"])
        self.assertEqual(result["value"], {
            "answers": {"a": "yes"},
            "evidence": {"a": "DOM: visible in desktop_top."},
        })
        self.assertNotIn("missing_field", result["value"])

    def test_does_not_recover_an_incomplete_value_or_invent_its_contents(self):
        raw = '{"answers":{"a":"yes"},"evidence":{"a":"DOM: visible'
        result = sanitize_json_response(raw, lambda value: accepts_object(value) and isinstance(value.get("evidence"), dict))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["method"], "requires_model_repair")

    def test_rejects_duplicate_top_level_keys_during_truncation_recovery(self):
        raw = '{"answers":{"a":"yes"},"answers":{"a":"no"}'
        result = sanitize_json_response(raw, accepts_object)
        self.assertEqual(result["status"], "failed")

    def test_truncated_observation_array_is_not_recovered_as_complete(self):
        raw = '{"observations":[{"cue_id":"hero_presence","source_path":["views","desktop_top"],"observation":"visible"}'
        result = sanitize_json_response(raw, lambda value: isinstance(value.get("observations"), list))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["method"], "requires_model_repair")


if __name__ == "__main__":
    unittest.main()
