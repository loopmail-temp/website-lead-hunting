from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from nim_prompt_preflight import (
    count_chat_template_tokens, repack_batches_by_exact_prompt_tokens,
    run_exact_prompt_preflight, _worst_case_synthesis_payload,
)
from nim_token_aware_pipeline import partition_evidence_packet, reconstruct_evidence_packet


class FakeTokenizer:
    name_or_path = "fake/nemotron"
    vocab_size = 32000

    def __init__(self, fixed_tokens=100):
        self.fixed_tokens = fixed_tokens
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        content = "".join(message["content"] for message in messages)
        if kwargs.get("tokenize") is False:
            return "<|im_start|>system\\n" + messages[0]["content"] + "<|im_end|>\\n<|im_start|>user\\n" + messages[1]["content"] + "<|im_end|>\\n<|im_start|>assistant\\n<think></think>"
        return list(range(self.fixed_tokens + len(content)))


def builders():
    def batch_prompt(batch, questions):
        return "BATCH:" + str(batch["batch_index"]) + ":" + str(batch["atoms"])
    def synthesis_prompt(payload, retry_focus, cue_prompt_fn):
        return "SYNTHESIS:" + str(payload) + cue_prompt_fn(evidence_text="payload")
    def cue_prompt_fn(evidence_text=None):
        return "CUES:" + str(evidence_text)
    def messages(prompt):
        return [{"role": "system", "content": "system instructions"},
                {"role": "user", "content": prompt}]
    return batch_prompt, synthesis_prompt, cue_prompt_fn, messages


class ExactPromptPreflightTests(unittest.TestCase):
    def test_chat_template_must_render_all_message_content(self):
        class IncompleteTemplateTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                if kwargs.get("tokenize") is False:
                    return "<|im_start|>assistant\\n<think></think>"
                return [1, 2]
        messages = [{"role": "system", "content": "SYSTEM BODY"},
                    {"role": "user", "content": "USER BODY"}]
        with self.assertRaisesRegex(ValueError, "omitted system/user message content"):
            count_chat_template_tokens(IncompleteTemplateTokenizer(), messages)

    def test_batch_encoding_counts_input_ids_not_wrapper_fields(self):
        class BatchEncodingTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                if kwargs.get("tokenize") is False:
                    return "<|im_start|>system\\n" + messages[0]["content"] + "<|im_end|>\\n<|im_start|>user\\n" + messages[1]["content"] + "<|im_end|>\\n<|im_start|>assistant\\n<think></think>"
                return {"input_ids": [[11, 12, 13, 14, 15]]}
        messages = [{"role": "system", "content": "SYSTEM"},
                    {"role": "user", "content": "USER"}]
        self.assertEqual(count_chat_template_tokens(BatchEncodingTokenizer(), messages), 5)

    def test_chat_template_count_includes_system_user_and_template_tokens(self):
        tokenizer = FakeTokenizer(fixed_tokens=17)
        messages = [{"role": "system", "content": "SYS"},
                    {"role": "user", "content": "USER"}]
        count = count_chat_template_tokens(tokenizer, messages)
        self.assertEqual(count, 17 + len("SYSUSER"))
        self.assertEqual(tokenizer.calls[0][1], {
            "tokenize": False, "add_generation_prompt": True, "enable_thinking": False
        })
        self.assertEqual(tokenizer.calls[1][1], {
            "tokenize": True, "add_generation_prompt": True, "enable_thinking": False
        })

    def test_exact_token_repacking_merges_batches_without_losing_source_atoms(self):
        packet = {
            "views": {
                "desktop_top": {
                    "records": [
                        {"text": f"Captured evidence record {index}: " + ("detail " * 45)}
                        for index in range(8)
                    ]
                }
            }
        }
        base_batches = partition_evidence_packet(
            packet, max_tokens=3000, reserved_tokens=500
        )
        self.assertGreater(len(base_batches), 1)

        def batch_prompt(batch, questions):
            return "BATCH:" + __import__("json").dumps(batch, separators=(",", ":")) + str(questions)

        def messages(prompt):
            return [{"role": "system", "content": "system instructions"},
                    {"role": "user", "content": prompt}]

        tokenizer = FakeTokenizer(fixed_tokens=1)
        exact_batches = repack_batches_by_exact_prompt_tokens(
            base_batches, tokenizer=tokenizer, questions={"cue": ["question"]},
            max_prompt_tokens=12000, batch_prompt_builder=batch_prompt,
            messages_builder=messages,
        )
        self.assertLess(len(exact_batches), len(base_batches))
        self.assertTrue(all(1 <= batch["max_observations"] <= 16 for batch in exact_batches))
        self.assertLessEqual(sum(batch["max_observations"] for batch in exact_batches), 1024)
        self.assertTrue(all(
            count_chat_template_tokens(tokenizer, messages(batch_prompt(batch, {"cue": ["question"]}))) <= 12000
            for batch in exact_batches
        ))
        original_paths = [
            atom["path"] for batch in base_batches for atom in batch["atoms"]
        ]
        repacked_paths = [
            atom["path"] for batch in exact_batches for atom in batch["atoms"]
        ]
        self.assertEqual(repacked_paths, original_paths)
        self.assertEqual(reconstruct_evidence_packet(exact_batches, source_packet=packet), packet)


    def test_worst_case_synthesis_preserves_repeated_fragment_paths_across_batches(self):
        source_path = ["views", "desktop_top", "ocr_text"]
        batches = [
            {"batch_index": 0, "max_observations": 1,
             "atoms": [{"path": source_path, "fragment_index": 0, "fragment_count": 2}]},
            {"batch_index": 1, "max_observations": 1,
             "atoms": [{"path": source_path, "fragment_index": 1, "fragment_count": 2}]},
        ]
        payload = _worst_case_synthesis_payload(batches, ["cue-a"], "f" * 64)
        self.assertEqual(payload["batch_count"], 2)
        self.assertEqual(payload["finding_count"], 2)
        first, second = payload["batch_results"]
        self.assertEqual(first[1][0][1], source_path)
        self.assertEqual(second[1][0][1], source_path)
        self.assertNotEqual(first[1][0][2], second[1][0][2])

    def test_batch_and_synthesis_completion_allowances_are_enforced(self):
        batch_builder, synthesis_builder, cue_prompt, messages = builders()
        tokenizer = FakeTokenizer(fixed_tokens=1)
        batches = [{"batch_index": 0, "atoms": [{"path": ["views", "desktop_top"]}]}]
        result = run_exact_prompt_preflight(
            tokenizer=tokenizer, batches=batches, questions={}, cue_ids=["cue-a"],
            source_packet_sha256="a" * 64, cue_prompt_fn=cue_prompt,
            retry_focus=[], max_request_tokens=10000,
            batch_completion_tokens=64000, synthesis_completion_tokens=8192,
            batch_prompt_builder=batch_builder, synthesis_prompt_builder=synthesis_builder,
            messages_builder=messages,
        )
        self.assertEqual(result["status"], "failed_closed")
        self.assertEqual(result["violations"][0]["request_kind"], "evidence_batch_analysis")

    def test_synthesis_budget_fails_closed_independently(self):
        batch_builder, synthesis_builder, cue_prompt, messages = builders()
        tokenizer = FakeTokenizer(fixed_tokens=1)
        def oversized_synthesis(payload, retry_focus, cue_prompt_fn):
            return "S" * 70000
        batches = [{"batch_index": 0, "atoms": [{"path": ["views", "desktop_top"]}]}]
        result = run_exact_prompt_preflight(
            tokenizer=tokenizer, batches=batches, questions={}, cue_ids=["cue-a"],
            source_packet_sha256="a" * 64, cue_prompt_fn=cue_prompt,
            retry_focus=[], max_request_tokens=70000,
            batch_completion_tokens=64000, synthesis_completion_tokens=8192,
            batch_prompt_builder=batch_builder, synthesis_prompt_builder=oversized_synthesis,
            messages_builder=messages,
        )
        self.assertTrue(result["batches"][0]["passes"])
        self.assertFalse(result["synthesis"]["passes"])
        self.assertEqual(result["violations"][0]["request_kind"], "final_cue_synthesis")

    def test_deferred_synthesis_does_not_reject_synthetic_worst_case(self):
        batch_builder, synthesis_builder, cue_prompt, messages = builders()
        tokenizer = FakeTokenizer(fixed_tokens=1)
        def oversized_synthesis(payload, retry_focus, cue_prompt_fn):
            return "S" * 70000
        batches = [
            {"batch_index": index, "max_observations": 16,
             "atoms": [{"path": ["views", "desktop_top", "records", index]}]}
            for index in range(87)
        ]
        result = run_exact_prompt_preflight(
            tokenizer=tokenizer, batches=batches, questions={}, cue_ids=["cue-a"],
            source_packet_sha256="a" * 64, cue_prompt_fn=cue_prompt,
            retry_focus=[], max_request_tokens=16384,
            batch_completion_tokens=100, synthesis_completion_tokens=8192,
            batch_prompt_builder=batch_builder, synthesis_prompt_builder=oversized_synthesis,
            messages_builder=messages, defer_synthesis=True,
        )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["violations"], [])
        self.assertEqual(
            result["synthesis"]["status"],
            "deferred_until_actual_batch_findings",
        )
        self.assertIsNone(result["synthesis"]["passes"])
        self.assertEqual(result["nim_requests_made"], 0)

    def test_synthesis_is_checked_separately_with_8192_completion(self):
        batch_builder, synthesis_builder, cue_prompt, messages = builders()
        tokenizer = FakeTokenizer(fixed_tokens=1)
        batches = [{"batch_index": 0, "atoms": [{"path": ["views", "desktop_top"]}]}]
        result = run_exact_prompt_preflight(
            tokenizer=tokenizer, batches=batches, questions={}, cue_ids=["cue-a"],
            source_packet_sha256="a" * 64, cue_prompt_fn=cue_prompt,
            retry_focus=[], max_request_tokens=100000,
            batch_completion_tokens=64000, synthesis_completion_tokens=8192,
            batch_prompt_builder=batch_builder, synthesis_prompt_builder=synthesis_builder,
            messages_builder=messages,
        )
        self.assertTrue(result["synthesis"]["passes"])
        self.assertEqual(result["synthesis"]["completion_tokens_reserved"], 8192)
        self.assertEqual(result["status"], "passed")


if __name__ == "__main__":
    unittest.main()
