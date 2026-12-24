"""Pure correctness, frame-integrity and SLA gates."""

from bench.profile import ShapeSpec
from bench.types import GateOutcome, RequestResult, RequestSpec


def classify_frame_codes(returned: list[str], expected: list[str]) -> str:
    raise NotImplementedError


def validate_json_payload(text: str, schema: dict | None) -> tuple[bool, str]:
    raise NotImplementedError


def is_repetition_loop(text: str) -> bool:
    raise NotImplementedError


def detect_self_contradiction(parsed: dict, schema_key: str) -> bool:
    raise NotImplementedError


def evaluate(
    spec: RequestSpec,
    result: RequestResult,
    shape: ShapeSpec,
    request_e2e_s: float,
    schema: dict | None = None,
) -> GateOutcome:
    raise NotImplementedError
