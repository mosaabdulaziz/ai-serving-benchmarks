"""Shared DTOs for the benchmark harness."""

from dataclasses import dataclass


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
