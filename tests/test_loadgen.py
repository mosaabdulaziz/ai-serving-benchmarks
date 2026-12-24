import asyncio
import time

import pytest

from bench.loadgen import (
    auto_stop_check,
    knee_bracket,
    run_closed_loop,
    run_open_loop,
)
from bench.results import CellRun
from bench.types import PreparedPayload, RequestResult, RequestSpec

THRESHOLDS = {
    "p99_s": 15.0,
    "min_goodput_ratio": 0.85,
    "max_error_rate": 0.02,
}


def _make_spec(index: int) -> RequestSpec:
    return RequestSpec(
        request_id=f"r-{index:06d}",
        shape="A",
        scenario="perimeter_intrusion",
        tier="short",
        seed=1234,
        expected_codes=["107", "233", "391"],
        payload_refs=[f"frame-{index}"],
        text_blocks=["system", "suffix"],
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


class FakePool:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.requests: list[tuple[str, str]] = []

    def get(self, shape: str, request_id: str) -> PreparedPayload:
        self.requests.append((shape, request_id))
        if self.delay_s:
            time.sleep(self.delay_s)
        return PreparedPayload(
            image_uris=["data:image/jpeg;base64,/9j/4AAQ"],
            video_uri=None,
            n_images=1,
        )


class FakeClient:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.calls: list[tuple[str, float]] = []

    async def send(
        self, spec: RequestSpec, payload: PreparedPayload, t_sched: float
    ) -> RequestResult:
        self.calls.append((spec.request_id, t_sched))
        t_send = time.monotonic()
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        t_end = time.monotonic()
        return RequestResult(
            request_id=spec.request_id,
            shape=spec.shape,
            scenario=spec.scenario,
            tier=spec.tier,
            t_sched=t_sched,
            t_send=t_send,
            t_first_token=t_end,
            t_first_content=t_end,
            t_last_token=t_end,
            t_end=t_end,
            usage={"prompt_tokens": 400, "completion_tokens": 16},
            usage_missing=False,
            finish_reason="stop",
            http_status=200,
            error_class=None,
            text_excerpt='{"verdict": "person_detected", "frame_codes": ["107"]}',
            itl={"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "gt_500ms": 0, "gt_1s": 0},
            n_images=payload.n_images,
            prep_ms=0.0,
            censored=False,
        )

    async def close(self) -> None:
        return None


def _make_summary(*, p99_s: float, goodput_ratio: float, error_rate: float) -> dict:
    e2e = {
        "p50": 500.0,
        "p90": 800.0,
        "p95": 1000.0,
        "p99": p99_s * 1000.0,
        "max": p99_s * 1000.0,
        "mean": 600.0,
    }
    return {
        "n_total": 100,
        "n_valid": 100,
        "error_rate": error_rate,
        "timeout_rate": 0.0,
        "goodput": 1.0,
        "goodput_ratio": goodput_ratio,
        "percentiles": {"e2e_ms": dict(e2e)},
        "percentiles_censored": {"e2e_ms": dict(e2e)},
        "flags": {
            "gpu_contended": False,
            "client_overloaded": False,
            "usage_missing": False,
            "censored_timeouts": 0,
        },
        "error_counts": {},
    }


async def test_closed_loop_runs_all_specs():
    specs = [_make_spec(i) for i in range(10)]
    client = FakeClient()
    pool = FakePool()
    run = await run_closed_loop(
        client, specs, pool, n_workers=2, warmup=2, shape="A"
    )
    assert isinstance(run, CellRun)
    assert len(client.calls) == 10
    assert len(pool.requests) == 10
    returned_ids = [r.request_id for r in run.warmup_results + run.results]
    assert sorted(returned_ids) == sorted(s.request_id for s in specs)
    assert run.wall_s >= 0.0
    assert isinstance(run.flags, dict)


async def test_closed_loop_results_count_matches_specs_minus_warmup():
    specs = [_make_spec(i) for i in range(10)]
    run = await run_closed_loop(
        FakeClient(), specs, FakePool(), n_workers=2, warmup=2, shape="A"
    )
    assert len(run.results) == len(specs) - 2 == 8
    assert len(run.warmup_results) == 2


async def test_open_loop_sends_per_schedule():
    specs = [_make_spec(i) for i in range(20)]
    schedule = [i * 0.005 for i in range(20)]
    client = FakeClient()
    run = await run_open_loop(
        client, specs, FakePool(), schedule, shape="A", max_inflight=64
    )
    assert len(run.results) == 20
    assert len(client.calls) == 20
    calls = dict(client.calls)
    assert set(calls) == {s.request_id for s in specs}
    t0 = calls[specs[0].request_id] - schedule[0]
    for spec, offset in zip(specs, schedule):
        assert calls[spec.request_id] == pytest.approx(t0 + offset, abs=1e-4)
    results = {r.request_id: r for r in run.results}
    assert set(results) == set(calls)
    for result in results.values():
        assert result.prep_ms >= 0.0
        assert result.t_sched == calls[result.request_id]
    assert run.flags.get("client_overloaded", False) is False


async def test_open_loop_max_inflight_guard_flags_cell():
    specs = [_make_spec(i) for i in range(12)]
    schedule = [i * 0.005 for i in range(12)]
    client = FakeClient(delay_s=0.03)
    run = await run_open_loop(
        client, specs, FakePool(), schedule, shape="A", max_inflight=2
    )
    assert len(client.calls) == 12
    assert len(run.results) == 12
    assert run.flags["client_overloaded"] is True


async def test_prep_ms_charged_when_payload_late():
    specs = [_make_spec(0)]
    client = FakeClient()
    pool = FakePool(delay_s=0.05)
    run = await run_open_loop(client, specs, pool, schedule=[0.0], shape="A")
    assert len(run.results) == 1
    result = run.results[0]
    assert result.prep_ms >= 40.0
    assert result.t_send - result.t_sched >= result.prep_ms / 1000.0 - 1e-3


def test_auto_stop_check_triggers_on_p99_breach():
    summary = _make_summary(p99_s=16.0, goodput_ratio=0.9, error_rate=0.0)
    reason = auto_stop_check(summary, THRESHOLDS)
    assert reason is not None
    assert "p99" in reason.lower()


def test_auto_stop_check_triggers_on_goodput_ratio():
    summary = _make_summary(p99_s=3.0, goodput_ratio=0.5, error_rate=0.0)
    reason = auto_stop_check(summary, THRESHOLDS)
    assert reason is not None
    assert "goodput" in reason.lower()


def test_auto_stop_check_triggers_on_error_rate():
    summary = _make_summary(p99_s=3.0, goodput_ratio=0.9, error_rate=0.05)
    reason = auto_stop_check(summary, THRESHOLDS)
    assert reason is not None
    assert "error" in reason.lower()


def test_auto_stop_check_passes_healthy_cell():
    summary = _make_summary(p99_s=3.0, goodput_ratio=0.9, error_rate=0.0)
    assert auto_stop_check(summary, THRESHOLDS) is None


def test_knee_bracket_returns_last_pass_first_fail():
    steps = [
        {"rate": 0.5, "passed": True},
        {"rate": 1.0, "passed": True},
        {"rate": 2.0, "passed": False},
        {"rate": 4.0, "passed": True},
    ]
    assert knee_bracket(steps) == (1.0, 2.0)
    assert (
        knee_bracket(
            [
                {"rate": 0.5, "passed": True},
                {"rate": 1.0, "passed": True},
            ]
        )
        is None
    )
