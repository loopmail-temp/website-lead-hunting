import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nim_json_recovery import diagnose_json_response, sanitize_json_response


class JsonDiagnosticTests(unittest.TestCase):
    def test_reports_syntax_error_without_response_values(self):
        raw = '{"observations":[{"cue_id":"private-cue","observation":'
        result = diagnose_json_response(raw, lambda obj: isinstance(obj.get("observations"), list))
        self.assertEqual(result["failure_kind"], "json_syntax_or_wrapper")
        self.assertEqual(result["json_error"]["type"], "JSONDecodeError")
        self.assertNotIn("private-cue", str(result))

    def test_reports_wrong_schema_keys_and_types_without_values(self):
        raw = '{"result":{"secret":"do-not-log"},"notes":["x"]}'
        result = diagnose_json_response(raw, lambda obj: isinstance(obj.get("observations"), list))
        self.assertEqual(result["failure_kind"], "schema_or_wrapper_mismatch")
        self.assertEqual(result["top_level_keys"], ["notes", "result"])
        self.assertEqual(result["top_level_value_types"]["result"], "dict")
        self.assertNotIn("do-not-log", str(result))

    def test_reports_non_object_json(self):
        result = diagnose_json_response('["not","an","object"]')
        self.assertEqual(result["failure_kind"], "wrong_top_level_type")

    def test_sanitizer_attaches_safe_diagnostics_on_rejection(self):
        result = sanitize_json_response('{"other":"value"}', lambda obj: isinstance(obj.get("observations"), list))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["diagnostics"]["failure_kind"], "schema_or_wrapper_mismatch")

    def test_valid_json_is_not_rejected(self):
        result = sanitize_json_response('{"observations":[]}', lambda obj: isinstance(obj.get("observations"), list))
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["value"], {"observations": []})


if __name__ == "__main__":
    unittest.main()
