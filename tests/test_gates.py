import json

from bench.gates import (
    classify_frame_codes,
    detect_self_contradiction,
    evaluate,
    is_repetition_loop,
    validate_json_payload,
)
from bench.profile import ShapeSpec
from bench.types import RequestResult, RequestSpec


def _compact_json(**overrides) -> str:
    payload = {
        "verdict": "person",
        "person_count": 2,
        "frame_codes": ["107", "233", "391"],
    }
    payload.update(overrides)
    return json.dumps(payload)


def _compact_schema() -> dict:
    return {
        "type": "object",
        "required": ["verdict", "person_count", "frame_codes"],
        "properties": {
            "verdict": {"type": "string"},
            "person_count": {"type": "integer"},
            "frame_codes": {"type": "array", "items": {"type": "string"}},
        },
    }


def _spec(**overrides) -> RequestSpec:
    fields = dict(
        request_id="r-000001",
        shape="A",
        scenario="perimeter_intrusion",
        tier="short",
        seed=1234,
        expected_codes=["107", "233", "391"],
        payload_refs=["f-0"],
        text_blocks=["Analyze the alarm frame and respond in JSON."],
        image_slots=[(0, 768, 432, "frame")],
        max_tokens=160,
        temperature=0.1,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.05,
        reasoning_effort="low",
        schema_key="compact",
        stream=True,
        timeout_s=30.0,
    )
    fields.update(overrides)
    return RequestSpec(**fields)


def _result(**overrides) -> RequestResult:
    fields = dict(
        request_id="r-000001",
        shape="A",
        scenario="perimeter_intrusion",
        tier="short",
        t_sched=-0.1,
        t_send=0.0,
        t_first_token=0.1,
        t_first_content=0.1,
        t_last_token=0.4,
        t_end=0.5,
        usage={"prompt_tokens": 400, "completion_tokens": 40},
        usage_missing=False,
        finish_reason="stop",
        http_status=200,
        error_class=None,
        text_excerpt=_compact_json(),
        itl={"p50": 0.05, "p95": 0.1, "p99": 0.1, "max": 0.1, "gt_500ms": 0, "gt_1s": 0},
        n_images=1,
        prep_ms=0.0,
        censored=False,
    )
    fields.update(overrides)
    return RequestResult(**fields)


def _compact_shape() -> ShapeSpec:
    return ShapeSpec(
        name="A",
        n_images=1,
        resolution=(768, 432),
        visual_path="image_url",
        tier="short",
        output_contract="compact",
        max_tokens=160,
        concurrency_gpu=(1, 4, 8, 16),
        concurrency_cpu=(1, 2),
        timeout_s=30.0,
        request_e2e_s=2.0,
        sla={"p50": 1.0, "p95": 2.0, "p99": 4.0},
        provisional=False,
        schema_key="compact",
    )


def _text_shape() -> ShapeSpec:
    return ShapeSpec(
        name="D16",
        n_images=16,
        resolution=(1280, 720),
        visual_path="image_url",
        tier="long",
        output_contract="text",
        max_tokens=600,
        concurrency_gpu=(1,),
        concurrency_cpu=(1,),
        timeout_s=60.0,
        request_e2e_s=30.0,
        sla=None,
        provisional=False,
        schema_key=None,
    )


def test_classify_frame_codes_pass_exact():
    expected = ["107", "233", "391"]
    assert classify_frame_codes(["107", "233", "391"], expected) == "pass"


def test_classify_frame_codes_fail_drop():
    assert classify_frame_codes(["107", "391"], ["107", "233", "391"]) == "fail"


def test_classify_frame_codes_fail_swap():
    assert classify_frame_codes(["233", "107", "391"], ["107", "233", "391"]) == "fail"


def test_classify_frame_codes_fail_duplicate():
    assert classify_frame_codes(["107", "107", "391"], ["107", "233", "391"]) == "fail"


def test_classify_frame_codes_inconclusive_foreign():
    assert classify_frame_codes(["107", "999", "391"], ["107", "233", "391"]) == "inconclusive"


def test_classify_frame_codes_inconclusive_missing_field():
    assert classify_frame_codes([], ["107", "233", "391"]) == "inconclusive"


def test_validate_json_payload_ok_and_bad():
    schema = _compact_schema()
    assert validate_json_payload(_compact_json(), schema) == (True, "")

    ok, reason = validate_json_payload("The person is walking near the fence.", schema)
    assert ok is False
    assert reason

    ok, reason = validate_json_payload("```json\n" + _compact_json() + "\n```", schema)
    assert ok is False
    assert reason


def test_repetition_loop_detected():
    assert is_repetition_loop("the cat the cat the cat the cat the cat") is True
    assert is_repetition_loop("A person walks along the perimeter fence at night.") is False


def test_self_contradiction_detected():
    assert detect_self_contradiction({"verdict": "no_person", "person_count": 2}, "compact") is True
    assert detect_self_contradiction({"verdict": "no_person", "person_count": 0}, "compact") is False


def test_evaluate_valid_and_sla_met():
    outcome = evaluate(_spec(), _result(), _compact_shape(), 2.0)
    assert outcome.valid is True
    assert outcome.sla_met is True
    assert outcome.frame_class == "pass"
    assert outcome.error_class is None


def test_evaluate_timeout_invalid():
    result = _result(
        error_class="timeout",
        finish_reason=None,
        http_status=None,
        censored=True,
        text_excerpt="",
    )
    outcome = evaluate(_spec(), result, _compact_shape(), 2.0)
    assert outcome.valid is False
    assert outcome.sla_met is False
    assert outcome.error_class == "timeout"


def test_evaluate_length_finish_invalid():
    result = _result(finish_reason="length")
    outcome = evaluate(_spec(), result, _compact_shape(), 2.0)
    assert outcome.valid is False
    assert "truncat" in outcome.reason.lower()


def test_evaluate_sla_breach():
    result = _result(t_end=3.0)
    outcome = evaluate(_spec(), result, _compact_shape(), 2.0)
    assert outcome.valid is True
    assert outcome.sla_met is False


def test_evaluate_plain_text_shape():
    spec = _spec(shape="D16", schema_key=None, expected_codes=[], max_tokens=600)
    shape = _text_shape()

    text_result = _result(shape="D16", text_excerpt="A person walks along the north fence.")
    assert evaluate(spec, text_result, shape, 30.0).valid is True

    empty_result = _result(shape="D16", text_excerpt="")
    assert evaluate(spec, empty_result, shape, 30.0).valid is False
