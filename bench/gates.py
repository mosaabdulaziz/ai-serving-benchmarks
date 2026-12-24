"""Pure correctness, frame-integrity and SLA gates."""

import json

from bench.profile import ShapeSpec
from bench.types import GateOutcome, RequestResult, RequestSpec

_TYPE_CHECKS = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float))
    and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}
_ABSENCE_VERDICTS = frozenset({"absent", "clear", "false", "no", "no_person", "none"})
_PRESENCE_VERDICTS = frozenset(
    {"person", "person_detected", "present", "true", "yes"}
)
_TEXT_CONTRACTS = frozenset({"text"})
_FRAME_CONTRACTS = frozenset({"compact", "detailed"})
_REPETITION_PERIODS = (1, 2, 3)
_MIN_REPETITIONS = 5


def classify_frame_codes(returned: list[str], expected: list[str]) -> str:
    got = [str(code) for code in returned]
    want = [str(code) for code in expected]
    if not got:
        return "inconclusive"
    if any(code not in set(want) for code in got):
        return "inconclusive"
    if got == want:
        return "pass"
    return "fail"


def _validate_object(value: dict, schema: dict, path: str) -> str:
    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if isinstance(key, str) and key not in value:
                return f"{path}: missing required key {key!r}"
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    for key, subschema in properties.items():
        if key in value:
            reason = _validate_value(value[key], subschema, f"{path}.{key}")
            if reason:
                return reason
    if schema.get("additionalProperties") is False:
        for key in value:
            if key not in properties:
                return f"{path}: unexpected key {key!r}"
    return ""


def _validate_array(value: list, schema: dict, path: str) -> str:
    items = schema.get("items")
    if not isinstance(items, dict):
        return ""
    for index, item in enumerate(value):
        reason = _validate_value(item, items, f"{path}[{index}]")
        if reason:
            return reason
    return ""


def _validate_value(value: object, schema: object, path: str) -> str:
    if not isinstance(schema, dict):
        return ""
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        checker = _TYPE_CHECKS.get(expected_type)
        if checker is not None and not checker(value):
            return f"{path}: expected {expected_type}"
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return f"{path}: value not in enum"
    if isinstance(value, dict):
        return _validate_object(value, schema, path)
    if isinstance(value, list):
        return _validate_array(value, schema, path)
    return ""


def validate_json_payload(text: str, schema: dict | None) -> tuple[bool, str]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc.msg}"
    if schema is None:
        if not isinstance(parsed, dict):
            return False, "JSON payload is not an object"
        return True, ""
    reason = _validate_value(parsed, schema, "$")
    if reason:
        return False, reason
    return True, ""


def is_repetition_loop(text: str) -> bool:
    tokens = text.lower().split()
    for period in _REPETITION_PERIODS:
        for start in range(len(tokens) - period + 1):
            unit = tokens[start : start + period]
            repeats = 1
            cursor = start + period
            while (
                cursor + period <= len(tokens)
                and tokens[cursor : cursor + period] == unit
            ):
                repeats += 1
                cursor += period
            if repeats >= _MIN_REPETITIONS:
                return True
    return False


def detect_self_contradiction(parsed: dict, schema_key: str) -> bool:
    if schema_key != "compact" or not isinstance(parsed, dict):
        return False
    verdict = parsed.get("verdict")
    count = parsed.get("person_count")
    if (
        not isinstance(verdict, str)
        or not isinstance(count, int)
        or isinstance(count, bool)
    ):
        return False
    normalized = verdict.strip().lower()
    if normalized in _ABSENCE_VERDICTS:
        return count > 0
    if normalized in _PRESENCE_VERDICTS:
        return count == 0
    return False


def _carries_frame_codes(
    schema: dict | None, spec: RequestSpec, shape: ShapeSpec
) -> bool:
    if schema is not None:
        properties = schema.get("properties")
        required = schema.get("required")
        return (isinstance(properties, dict) and "frame_codes" in properties) or (
            isinstance(required, list) and "frame_codes" in required
        )
    return shape.output_contract in _FRAME_CONTRACTS and bool(spec.expected_codes)


def _extract_frame_codes(parsed: object) -> list[str]:
    if not isinstance(parsed, dict):
        return []
    raw = parsed.get("frame_codes")
    if not isinstance(raw, list):
        return []
    return [str(code) for code in raw]


def _evaluate_text(result: RequestResult, request_e2e_s: float) -> GateOutcome:
    text = result.text_excerpt
    if not text.strip():
        return GateOutcome(False, False, "n/a", "empty", "empty text")
    if is_repetition_loop(text):
        return GateOutcome(False, False, "n/a", "repetition", "repetition loop")
    sla_met = (result.t_end - result.t_send) <= request_e2e_s
    return GateOutcome(True, sla_met, "n/a", None, "")


def _evaluate_json(
    spec: RequestSpec,
    result: RequestResult,
    shape: ShapeSpec,
    request_e2e_s: float,
    schema: dict | None,
) -> GateOutcome:
    ok, reason = validate_json_payload(result.text_excerpt, schema)
    if not ok:
        return GateOutcome(False, False, "n/a", "invalid_json", reason)
    parsed = json.loads(result.text_excerpt)
    frame_class = "n/a"
    if _carries_frame_codes(schema, spec, shape):
        returned = _extract_frame_codes(parsed)
        frame_class = classify_frame_codes(returned, spec.expected_codes)
        if frame_class == "fail":
            return GateOutcome(
                False, False, "fail", "frame_fail", "frame codes mismatch"
            )
        if frame_class == "inconclusive":
            return GateOutcome(
                False,
                False,
                "inconclusive",
                "frame_inconclusive",
                "frame codes inconclusive",
            )
    schema_key = shape.schema_key or spec.schema_key or ""
    if detect_self_contradiction(parsed, schema_key):
        return GateOutcome(
            False, False, frame_class, "invalid_json", "self-contradiction"
        )
    sla_met = (result.t_end - result.t_send) <= request_e2e_s
    return GateOutcome(True, sla_met, frame_class, None, "")


def evaluate(
    spec: RequestSpec,
    result: RequestResult,
    shape: ShapeSpec,
    request_e2e_s: float,
    schema: dict | None = None,
) -> GateOutcome:
    if result.error_class is not None:
        return GateOutcome(
            False, False, "n/a", result.error_class, result.error_class
        )
    if result.http_status is not None and result.http_status != 200:
        return GateOutcome(
            False, False, "n/a", "http", f"HTTP status {result.http_status}"
        )
    if result.finish_reason != "stop":
        if result.finish_reason == "length":
            return GateOutcome(
                False, False, "n/a", "truncated", "truncated: finish_reason=length"
            )
        return GateOutcome(
            False,
            False,
            "n/a",
            "truncated",
            f"unexpected finish_reason {result.finish_reason!r}",
        )
    if shape.schema_key is None or shape.output_contract in _TEXT_CONTRACTS:
        return _evaluate_text(result, request_e2e_s)
    return _evaluate_json(spec, result, shape, request_e2e_s, schema)
