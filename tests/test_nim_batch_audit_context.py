from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import nim_text_evidence_adapter as adapter


class BatchAuditContextTests(unittest.TestCase):
    def test_context_is_published_on_adapter_module_for_assessment_audit(self):
        canonical_batch = {
            "batch_index": 2,
            "batch_count": 5,
            "source_packet_sha256": "a" * 64,
            "atoms": [{"path": ["canonical", "evidence", 0], "value": "private path"}],
        }
        model_batch = {
            "atoms": [{"source_ref": "s002_r_000", "value": "private path"}],
        }

        adapter.set_current_batch_audit_context(canonical_batch, model_batch)

        self.assertIs(adapter.CURRENT_BATCH_AUDIT_CONTEXT["batch"], canonical_batch)
        self.assertIs(adapter.CURRENT_BATCH_AUDIT_CONTEXT["model_batch"], model_batch)
        self.assertNotIn("path", adapter.CURRENT_BATCH_AUDIT_CONTEXT["model_batch"]["atoms"][0])

    def test_each_batch_replaces_previous_audit_context(self):
        first = {"batch_index": 0, "atoms": [{"path": ["first"]}]}
        second = {"batch_index": 1, "atoms": [{"path": ["second"]}]}

        adapter.set_current_batch_audit_context(first, {"atoms": []})
        adapter.set_current_batch_audit_context(second, {"atoms": [{"source_ref": "s001_r_000"}]})

        self.assertIs(adapter.CURRENT_BATCH_AUDIT_CONTEXT["batch"], second)


if __name__ == "__main__":
    unittest.main()
