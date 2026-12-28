from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from nim_prompt_preflight import count_chat_template_tokens, run_exact_prompt_preflight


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
