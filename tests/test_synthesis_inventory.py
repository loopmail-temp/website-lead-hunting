import pytest

from nim_token_aware_pipeline import (
    partition_evidence_packet,
    run_multicall_pipeline,
    synthesis_inventory_diagnostics,
    validate_synthesis_result,
)


def _complete(ids):
    return {
        "cue_answers": {cue_id: "not_visible" for cue_id in ids},
        "cue_evidence": {cue_id: "The supplied evidence does not establish this cue." for cue_id in ids},
    }


def test_synthesis_inventory_diagnostics_identifies_missing_cue_ids():
    result = _complete(["cue_a"])
    diagnostic = synthesis_inventory_diagnostics(result, ["cue_a", "cue_b"])
    assert diagnostic["missing_answer_ids"] == ["cue_b"]
    assert diagnostic["missing_evidence_ids"] == ["cue_b"]
    assert diagnostic["unexpected_answer_ids"] == []
    assert diagnostic["duplicate_cue_ids"] == []


def test_synthesis_inventory_validator_rejects_missing_cue_ids():
    result = _complete(["cue_a"])
    with pytest.raises(ValueError, match="exactly match the production cue inventory"):
        validate_synthesis_result(result, ["cue_a", "cue_b"])


def test_synthesis_inventory_validator_rejects_unexpected_cue_ids():
    result = _complete(["cue_a", "cue_b", "cue_extra"])
    diagnostic = synthesis_inventory_diagnostics(result, ["cue_a", "cue_b"])
    assert diagnostic["unexpected_answer_ids"] == ["cue_extra"]
    assert diagnostic["unexpected_evidence_ids"] == ["cue_extra"]
    with pytest.raises(ValueError, match="exactly match"):
        validate_synthesis_result(result, ["cue_a", "cue_b"])


def test_synthesis_inventory_validator_rejects_duplicate_raw_cue_ids():
    result = _complete(["cue_a", "cue_b"])
    result["_duplicate_cue_ids"] = ["cue_b", "cue_b"]
    diagnostic = synthesis_inventory_diagnostics(result, ["cue_a", "cue_b"])
    assert diagnostic["duplicate_cue_ids"] == ["cue_b"]
    with pytest.raises(ValueError, match="exactly match"):
        validate_synthesis_result(result, ["cue_a", "cue_b"])


def test_multicall_pipeline_recovers_only_missing_cues_once_and_revalidates():
    ids = ["cue_a", "cue_b"]
    packet = {"evidence": "captured source"}
    batches = partition_evidence_packet(packet, max_tokens=4096, reserved_tokens=512)
    recovery_calls = []

    def analyze(_batch):
        return {"observations": []}

    def synthesize(_payload):
        return _complete(["cue_a"])

    def repair(_payload, missing_ids, original):
        recovery_calls.append((list(missing_ids), dict(original)))
        assert missing_ids == ["cue_b"]
        return _complete(["cue_b"])

    result = run_multicall_pipeline(
        packet, analyze, synthesize, ids,
        max_tokens=4096, reserved_tokens=512,
        prepared_batches=batches, repair_synthesis=repair,
    )

    assert result["status"] == "completed"
    assert set(result["synthesis"]["cue_answers"]) == set(ids)
    assert set(result["synthesis"]["cue_evidence"]) == set(ids)
    assert len(recovery_calls) == 1


def test_multicall_pipeline_does_not_recover_unexpected_or_duplicate_ids():
    ids = ["cue_a", "cue_b"]
    packet = {"evidence": "captured source"}
    batches = partition_evidence_packet(packet, max_tokens=4096, reserved_tokens=512)
    calls = []

    def analyze(_batch):
        return {"observations": []}

    result = _complete(["cue_a", "cue_b", "cue_extra"])
    def synthesize(_payload):
        return result

    def repair(*_args):
        calls.append(True)
        return _complete(["cue_b"])

    with pytest.raises(ValueError, match="exactly the requested cue inventory"):
        run_multicall_pipeline(
            packet, analyze, synthesize, ids,
            max_tokens=4096, reserved_tokens=512,
            prepared_batches=batches, repair_synthesis=repair,
        )
    assert calls == [True]

    result = _complete(ids)
    result["_duplicate_cue_ids"] = ["cue_a"]
    with pytest.raises(ValueError, match="exactly the requested cue inventory"):
        run_multicall_pipeline(
            packet, analyze, lambda _payload: result, ids,
            max_tokens=4096, reserved_tokens=512,
            prepared_batches=batches, repair_synthesis=repair,
        )
    assert calls == [True, True]
