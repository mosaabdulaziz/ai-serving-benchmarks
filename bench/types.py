"""Shared DTOs and primitives for the benchmark harness."""

import hashlib
import random
from dataclasses import dataclass


def frame_codes_for_request(shape: str, request_id: str, n: int) -> list[str]:
    """Return n unique, numerically-ascending 3-digit codes for a request.

    Codes are keyed on (shape, request_id) alone -- never the generation seed --
    so the simulator's expected_codes and the payload pool's drawn plate digits
    stay in sync even when the CLI reassigns request ids per cell.
    """
    if n < 0 or n > 1000:
        raise ValueError(f"cannot draw {n} unique frame codes from 000-999")
    key = f"{shape}|{request_id}".encode()
    digest = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    values = sorted(random.Random(digest).sample(range(1000), n))
    return [f"{value:03d}" for value in values]


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    shape: str
    scenario: str
    tier: str
    seed: int
    expected_codes: list[str]
    payload_refs: list[str]
    text_blocks: list[str]
    image_slots: list[tuple[int, int, int, str]]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    repetition_penalty: float
    reasoning_effort: str | None
    schema_key: str | None
    stream: bool
    timeout_s: float


@dataclass
class PreparedPayload:
    image_uris: list[str]
    video_uri: str | None
    n_images: int


@dataclass
class RequestResult:
    request_id: str
    shape: str
    scenario: str
    tier: str
    t_sched: float
    t_send: float
    t_first_token: float | None
    t_first_content: float | None
    t_last_token: float | None
    t_end: float
    usage: dict | None
    usage_missing: bool
    finish_reason: str | None
    http_status: int | None
    error_class: str | None
    text_excerpt: str
    itl: dict
    n_images: int
    prep_ms: float
    censored: bool


@dataclass(frozen=True)
class GateOutcome:
    valid: bool
    sla_met: bool
    frame_class: str
    error_class: str | None
    reason: str
