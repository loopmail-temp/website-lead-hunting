import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nim_json_recovery import sanitize_json_response, extract_valid_json


def accepts_object(value):
    return isinstance(value, dict) and isinstance(value.get("answers"), dict)


def test_strips_markdown_fences_and_surrounding_prose():
    result = sanitize_json_response('Result follows:\n```json\n{"answers":{"a":"yes"}}\n```', accepts_object)
    assert result["status"] == "recovered"
    assert result["value"] == {"answers": {"a": "yes"}}


def test_removes_trailing_commas_without_changing_values():
    result = sanitize_json_response('{"answers":{"a":"yes",},}', accepts_object)
    assert result["status"] == "recovered"
    assert result["method"] == "trailing_comma_removal"
    assert result["value"]["answers"]["a"] == "yes"


def test_truncated_json_is_not_synthetically_closed():
    result = sanitize_json_response('{"answers":{"a":"yes"', accepts_object)
    assert result["status"] == "failed"
    assert result["method"] == "requires_model_repair"


def test_missing_required_shape_is_not_accepted():
    result = sanitize_json_response('{"other":"value"}', accepts_object)
    assert result["status"] == "failed"


def test_multiple_json_objects_are_ambiguous():
    result = sanitize_json_response('{"answers":{}} then {"answers":{"a":"no"}}', accepts_object)
    assert result["status"] == "failed"


def test_extract_valid_json_rejects_multiple_matches():
    assert extract_valid_json('{"answers":{}} {"answers":{"a":"yes"}}', accepts_object) is None



def test_recovers_only_complete_top_level_members_from_truncated_object():
    raw = '{"answers":{"a":"yes"},"evidence":{"a":"DOM: visible in desktop_top."}'
    result = sanitize_json_response(raw, lambda value: accepts_object(value) and isinstance(value.get("evidence"), dict))
    assert result["status"] == "recovered"
    assert result["method"] == "complete_members_before_truncation"
    assert result["partial"] is True
    assert result["value"] == {
        "answers": {"a": "yes"},
        "evidence": {"a": "DOM: visible in desktop_top."},
    }
    assert "missing_field" not in result["value"]


def test_does_not_recover_an_incomplete_value_or_invent_its_contents():
    raw = '{"answers":{"a":"yes"},"evidence":{"a":"DOM: visible'
    result = sanitize_json_response(raw, lambda value: accepts_object(value) and isinstance(value.get("evidence"), dict))
    assert result["status"] == "failed"
    assert result["method"] == "requires_model_repair"


def test_rejects_duplicate_top_level_keys_during_truncation_recovery():
    raw = '{"answers":{"a":"yes"},"answers":{"a":"no"}'
    result = sanitize_json_response(raw, accepts_object)
    assert result["status"] == "failed"

 
def test_truncated_observation_array_is_not_recovered_as_complete():
    raw = '{"observations":[{"cue_id":"hero_presence","source_path":["views","desktop_top"],"observation":"visible"}'
    result = sanitize_json_response(raw, lambda value: isinstance(value.get("observations"), list))
    assert result["status"] == "failed"
    assert result["method"] == "requires_model_repair"
