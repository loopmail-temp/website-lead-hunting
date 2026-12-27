import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.workflow_preflight import run_preflight


class WorkflowPreflightTests(unittest.TestCase):
    def _fixture(self, root: Path, profile: dict) -> Path:
        (root / "config").mkdir()
        (root / "src").mkdir()
        (root / "src" / "ok.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "config" / "input.json").write_text('{"ok": true}\n', encoding="utf-8")
        manifest = {"default_profile": "test", "profiles": {"test": profile}}
        path = root / "config" / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_ready_when_all_declared_prerequisites_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._fixture(root, {
                "required_paths": ["src/ok.py"],
                "json_files": ["config/input.json"],
                "python_compile": ["src/ok.py"],
            })
            result = run_preflight(root, manifest)
            self.assertEqual(result["decision"], "ready")
            self.assertEqual(result["summary"]["failed"], 0)

    def test_missing_path_and_invalid_json_block_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._fixture(root, {
                "required_paths": ["src/missing.py"],
                "json_files": ["config/input.json"],
            })
            (root / "config" / "input.json").write_text("{broken", encoding="utf-8")
            result = run_preflight(root, manifest)
            self.assertEqual(result["decision"], "blocked")
            self.assertEqual(result["summary"]["failed"], 2)

    def test_repository_and_branch_mismatch_are_blockers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._fixture(root, {
                "repository": "expected/repo",
                "ref": "safe-branch",
            })
            with patch.dict(os.environ, {
                "GITHUB_REPOSITORY": "wrong/repo",
                "GITHUB_REF_NAME": "main",
            }):
                result = run_preflight(root, manifest)
            self.assertEqual(result["decision"], "blocked")
            self.assertEqual(result["summary"]["failed"], 2)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._fixture(root, {"required_paths": ["../outside"]})
            result = run_preflight(root, manifest)
            self.assertEqual(result["decision"], "blocked")
            self.assertIn("escapes repository root", result["checks"][0]["detail"])

    def test_unknown_profile_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._fixture(root, {})
            with self.assertRaises(ValueError):
                run_preflight(root, manifest, "missing")


if __name__ == "__main__":
    unittest.main()
