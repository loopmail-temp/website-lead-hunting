import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nim_text_evidence_adapter as adapter


def evidence_schema(value):
    if not isinstance(value, dict):
        return False
    answers = value.get("answers")
    evidence = value.get("evidence")
    return (
        isinstance(answers, dict)
        and answers.get("mobile_navigation") == "yes"
        and isinstance(evidence, dict)
        and isinstance(evidence.get("mobile_navigation"), str)
        and evidence["mobile_navigation"].startswith("DOM:")
    )


def test_actual_adapter_recovers_complete_members_without_model_repair(monkeypatch, capsys):
    # The response contains all original findings and evidence, but is truncated
    # before its JSON containers close. Local sanitization must not complete it.
    original = (
        '{"answers":{"mobile_navigation":"yes"},'
        '"evidence":{"mobile_navigation":'
        '"DOM: Services disclosure exposes the nested panel."}'
    )
    expected = {
        "answers": {"mobile_navigation": "yes"},
        "evidence": {
            "mobile_navigation": "DOM: Services disclosure exposes the nested panel."
        },
    }
    calls = []

    def fake_post_text(api_key, prompt, max_tokens=8192, state=None, assets=None,
                       request_kind="primary_assessment"):
        calls.append({"request_kind": request_kind})
        return {"model": "test/nim-repair"}, json.dumps(expected)

    monkeypatch.setattr(adapter, "_post_text", fake_post_text)
    monkeypatch.setattr(adapter, "CURRENT_API_KEY", "controlled-test-key", raising=False)

    parsed = adapter._parse_json(original, evidence_schema)

    assert calls == []
    assert evidence_schema(parsed)
    assert parsed == expected  # No answer or evidence finding changed.
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert any(event.get("event") == "nim_json_sanitized" and
               event.get("method") == "complete_members_before_truncation" and
               event.get("partial") is True for event in events)


def test_actual_adapter_rejects_repair_that_fails_original_evidence_predicate(monkeypatch, capsys):
    original = (
        '{"answers":{"mobile_navigation":"yes"},'
        '"evidence":{"mobile_navigation":'
        '"DOM: Services disclosure exposes the nested panel.'
    )
    altered = {
        "answers": {"mobile_navigation": "no"},
        "evidence": {"mobile_navigation": "DOM: Services disclosure exposes the nested panel."},
    }

    def fake_post_text(api_key, prompt, max_tokens=8192, state=None, assets=None,
                       request_kind="primary_assessment"):
        assert request_kind == "json_format_repair"
        return {"model": "test/nim-repair"}, json.dumps(altered)

    monkeypatch.setattr(adapter, "_preflight_json_repair_budget", lambda prompt: {"prompt_tokens": 123, "completion_tokens": 4096, "request_ceiling": 131745, "context_reserve": 1024})
    monkeypatch.setattr(adapter, "_post_text", fake_post_text)
    monkeypatch.setattr(adapter, "CURRENT_API_KEY", "controlled-test-key", raising=False)

    with pytest.raises(ValueError, match="could not be recovered"):
        adapter._parse_json(original, evidence_schema)

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert any(event.get("event") == "nim_json_repair_rejected" for event in events)



def test_repair_failure_logs_bounded_sanitized_cause(monkeypatch, capsys):
    original = '{"answers":{"mobile_navigation":"yes"},"evidence":{"mobile_navigation":"DOM: cut off'
    def failing_post_text(api_key, prompt, max_tokens=8192, state=None, assets=None,
                          request_kind="primary_assessment"):
        raise RuntimeError("provider timeout; token=super-secret-value https://example.test/path?key=private")

    monkeypatch.setattr(adapter, "_preflight_json_repair_budget", lambda prompt: {"prompt_tokens": 123, "completion_tokens": 4096, "request_ceiling": 131745, "context_reserve": 1024})
    monkeypatch.setattr(adapter, "_post_text", failing_post_text)
    monkeypatch.setattr(adapter, "CURRENT_API_KEY", "controlled-test-key", raising=False)
    with pytest.raises(ValueError, match="could not be recovered"):
        adapter._parse_json(original, evidence_schema)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    failure = next(event for event in events if event.get("event") == "nim_json_repair_failed")
    assert failure["error_type"] == "RuntimeError"
    assert "provider timeout" in failure["error_summary"]
    assert "super-secret-value" not in failure["error_summary"]
    assert "private" not in failure["error_summary"]
    assert len(failure["error_summary"]) <= 240



def test_repair_uses_full_original_and_rejects_completion_at_token_cap(monkeypatch, capsys):
    original = '{"answers":{"mobile_navigation":"yes"},"evidence":{"mobile_navigation":"' + ("DOM evidence " * 2200) + 'CUT_MARKER'
    captured = {}

    def fake_preflight(prompt):
        assert "CUT_MARKER" in prompt
        assert len(prompt) > 24000
        return {"prompt_tokens": 9000, "completion_tokens": 12000,
                "request_ceiling": 131745, "context_reserve": 1024}

    def fake_post_text(api_key, prompt, max_tokens=8192, state=None, assets=None,
                       request_kind="primary_assessment"):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return {"model": "test/nim-repair",
                "choices": [{"finish_reason": "length"}],
                "usage": {"completion_tokens": max_tokens}}, json.dumps({
                    "answers": {"mobile_navigation": "yes"},
                    "evidence": {"mobile_navigation": "DOM: recovered"}
                })

    monkeypatch.setattr(adapter, "_preflight_json_repair_budget", fake_preflight)
    monkeypatch.setattr(adapter, "_post_text", fake_post_text)
    monkeypatch.setattr(adapter, "CURRENT_API_KEY", "controlled-test-key", raising=False)

    with pytest.raises(ValueError, match="could not be recovered"):
        adapter._parse_json(original, evidence_schema)

    assert "CUT_MARKER" in captured["prompt"]
    assert captured["max_tokens"] == 12000
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert any(event.get("event") == "nim_json_repair_rejected" and
               event.get("reason") == "repair_completion_hit_token_limit" for event in events)
