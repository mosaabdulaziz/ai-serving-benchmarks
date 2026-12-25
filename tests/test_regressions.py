"""Regression tests for bugs and spec mismatches fixed in the 2026-12-25 audit."""

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import yaml

from bench.cli import main
from bench.client import StreamClient, _build_messages, compute_itl
from bench.loadgen import run_open_loop
from bench.mock_server import MockScript, create_server
from bench.payloads import PayloadPool
from bench.profile import PromptTier, ShapeSpec, WorkloadProfile
from bench.report import render_report
from bench.results import summarize_cell
from bench.simulate import gen_requests
from bench.telemetry import EngineMetricsSampler
from bench.textgen import Calibration
from bench.types import GateOutcome, PreparedPayload, RequestResult, RequestSpec

_EXACT_RECIPE = {
    "kind": "frame_codes",
    "echo": "exact",
    "usage": {"prompt_tokens": 400, "completion_tokens": 12},
    "include_usage": True,
    "finish_reason": "stop",
}

_AUDIT_PROFILE_YAML = """\
shapes:
  A:
    name: A
    n_images: 1
    resolution: [768, 432]
    visual_path: image_url
    tier: short
    output_contract: compact
    max_tokens: 160
    concurrency_gpu: [1, 4, 8, 16]
    concurrency_cpu: [1, 2]
    timeout_s: 30.0
    request_e2e_s: 2.0
    sla: {p50: 1.0, p95: 2.0, p99: 4.0}
    provisional: false
    schema_key: compact
  C-images:
    name: C-images
    n_images: 2
    resolution: [384, 384]
    visual_path: image_url
    tier: short
    output_contract: detailed
    max_tokens: 160
    concurrency_gpu: [1, 2]
    concurrency_cpu: [1]
    timeout_s: 30.0
    request_e2e_s: 4.0
    sla: {p50: 2.0, p95: 4.0, p99: 6.0}
    provisional: false
    schema_key: detailed
  C-video:
    name: C-video
    n_images: 2
    resolution: [384, 384]
    visual_path: video_url
    tier: short
    output_contract: detailed
    max_tokens: 160
    concurrency_gpu: [1, 2]
    concurrency_cpu: [1]
    timeout_s: 30.0
    request_e2e_s: 4.0
    sla: {p50: 2.0, p95: 4.0, p99: 6.0}
    provisional: false
    schema_key: detailed
tiers:
  short: {target_tokens: 400}
  medium: {target_tokens: 800}
  long: {target_tokens: 1200}
scenarios:
  perimeter_intrusion:
    key: perimeter_intrusion
    zone_rule: No person may enter the perimeter zone outside business hours.
    alert_type: intrusion
    detections: [person]
    chat_question: Was a person detected in the perimeter zone?
  loitering:
    key: loitering
    zone_rule: Loitering longer than 30 seconds is prohibited.
    alert_type: loitering
    detections: [person]
    chat_question: Is anyone loitering near the entrance?
schemas:
  compact:
    name: compact_verdict
    strict: true
    schema:
      type: object
      properties:
        frame_codes:
          type: array
          items: {type: string}
      required: [frame_codes]
      additionalProperties: false
  detailed:
    name: detailed_incident
    strict: true
    schema:
      type: object
      properties:
        frame_codes:
          type: array
          items: {type: string}
      required: [frame_codes]
      additionalProperties: false
weights: {A: 0.7, C-images: 0.15, C-video: 0.15}
thresholds:
  hard_stop: {p99_s: 15.0, goodput_ratio: 0.85, error_rate: 0.02}
  degradation: {p95_s: 2.0, p50_drift: 0.25}
sampling:
  temperature: 0.15
  top_p: 0.9
  top_k: 20
  repetition_penalty: 1.05
  reasoning_effort: low
schedules:
  ramp:
    gpu: [0.5, 1, 2]
    cpu: [0.1]
    tier_mix: {short: 0.3, medium: 0.5, long: 0.2}
  storm: {burst_count: 5, burst_window_s: 1.0}
  mixed: {heavy_shape: C-images, heavy_every_s: 0.5}
seeds:
  default: 1234
"""


def _write_profile(tmp_path: Path, text: str = _AUDIT_PROFILE_YAML) -> Path:
    path = tmp_path / "profile.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _make_profile() -> WorkloadProfile:
    shapes = {
        "A": ShapeSpec(
            name="A",
            n_images=1,
            resolution=(64, 64),
            visual_path="image_url",
            tier="short",
            output_contract="compact",
            max_tokens=160,
            concurrency_gpu=(1, 4),
            concurrency_cpu=(1,),
            timeout_s=30.0,
            request_e2e_s=2.0,
            sla={"p50": 1.0, "p95": 2.0, "p99": 4.0},
            provisional=False,
            schema_key="compact",
        ),
        "D16": ShapeSpec(
            name="D16",
            n_images=4,
            resolution=(64, 64),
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
        ),
    }
    tiers = {
        "short": PromptTier(name="short", target_tokens=400),
        "medium": PromptTier(name="medium", target_tokens=1400),
        "long": PromptTier(name="long", target_tokens=4000),
    }
    scenarios = {
        "perimeter_intrusion": {
            "key": "perimeter_intrusion",
            "zone_rule": "No person allowed.",
            "alert_type": "intrusion",
            "detections": ["person"],
            "chat_question": "Is a person present?",
        },
        "loitering": {
            "key": "loitering",
            "zone_rule": "No loitering allowed.",
            "alert_type": "loitering",
            "detections": ["person"],
            "chat_question": "Is anyone loitering?",
        },
    }
    return WorkloadProfile(
        path=Path("audit.yaml"),
        shapes=shapes,
        tiers=tiers,
        scenarios=scenarios,
        schemas={},
        weights={"A": 0.9, "D16": 0.1},
        thresholds={},
        sampling={
            "temperature": 0.15,
            "top_p": 0.9,
            "top_k": 20,
            "repetition_penalty": 1.05,
            "reasoning_effort": "low",
        },
        schedules={},
        seeds={"default": 1234},
    )


@contextmanager
def _running_mock(recipes, metrics_adapter=None):
    server = create_server(
        port=0,
        script=MockScript(recipes=list(recipes)),
        metrics_adapter=metrics_adapter,
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        port = server.server_address[1]
        yield server, f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_lookahead_pool_no_deadlock_and_bounded_ram():
    pool = PayloadPool(_make_profile(), seed=123, strategy="lookahead", max_inflight=4)
    ids = [f"r-{i:06d}" for i in range(50)]
    pool.prepare("A", ids)
    for request_id in ids:
        payload = pool.get("A", request_id)
        assert payload.n_images == 1
    state = pool._states["A"]
    assert len(state.prepared) == 0
    assert pool.stats()["count"] == 50


def test_static_prefix_invariant_across_scenarios_and_calibration_applied():
    profile = _make_profile()
    specs = gen_requests(profile, seed=7, count=20, shape="A", tier_mix={"short": 1.0})
    prefixes = {spec.text_blocks[0] for spec in specs}
    assert len(prefixes) == 1
    prefix = next(iter(prefixes))
    assert "Zone rule:" not in prefix
    assert "Camera:" not in prefix
    assert "Zone rule:" in specs[0].text_blocks[-1]

    cal_small = Calibration(
        model_slug="m",
        tokens_per_filler_sentence=20.0,
        measured={"short": 400},
        created_utc="2026-12-25T00:00:00Z",
    )
    cal_large = Calibration(
        model_slug="m",
        tokens_per_filler_sentence=5.0,
        measured={"short": 400},
        created_utc="2026-12-25T00:00:00Z",
    )
    s_small = gen_requests(profile, seed=7, count=1, shape="A", calibration=cal_small)[0]
    s_large = gen_requests(profile, seed=7, count=1, shape="A", calibration=cal_large)[0]
    assert len(s_large.text_blocks[0]) > len(s_small.text_blocks[0])


def test_compute_itl_normalizes_by_estimated_tokens_not_chars():
    # Two consecutive 0.1s gaps across 3 chunks of 20 chars each.
    # Total chars = 60, completion_tokens = 6 => 2 tokens per chunk => 0.05s/tok.
    timeline = [(0.0, 20, 0), (0.1, 20, 0), (0.2, 20, 0)]
    itl = compute_itl(timeline, completion_tokens=6)
    assert itl["p50"] == pytest.approx(0.05)
    assert itl["max"] == pytest.approx(0.1)

    # Without completion_tokens, each chunk counts as 1 token => raw gap.
    itl_fallback = compute_itl(timeline, completion_tokens=None)
    assert itl_fallback["p50"] == pytest.approx(0.1)


def test_chat_d_shape_interleaves_camera_headers_with_images():
    spec = RequestSpec(
        request_id="r-1",
        shape="D16",
        scenario="loitering",
        tier="long",
        seed=1,
        expected_codes=["101", "102", "103", "104"],
        payload_refs=[],
        text_blocks=[
            "SYSTEM",
            "Camera cam-01: frames 0-1",
            "Camera cam-02: frames 2-3",
            "Suffix line",
        ],
        image_slots=[],
        max_tokens=600,
        temperature=0.1,
        top_p=0.9,
        top_k=None,
        repetition_penalty=1.0,
        reasoning_effort=None,
        schema_key=None,
        stream=True,
        timeout_s=60.0,
    )
    payload = PreparedPayload(
        image_uris=["u0", "u1", "u2", "u3"], video_uri=None, n_images=4
    )
    messages = _build_messages(spec, payload)
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    types_and_vals = [
        (part["type"], part.get("text") or part["image_url"]["url"])
        for part in messages[1]["content"]
    ]
    assert types_and_vals == [
        ("text", "Camera cam-01: frames 0-1"),
        ("image_url", "u0"),
        ("image_url", "u1"),
        ("text", "Camera cam-02: frames 2-3"),
        ("image_url", "u2"),
        ("image_url", "u3"),
        ("text", "Suffix line"),
    ]


def test_no_stream_mode_and_extra_body_false(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    with _running_mock([_EXACT_RECIPE]) as (server, base_url):
        code = main(
            [
                "sweep",
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--shapes",
                "A",
                "--concurrency",
                "1",
                "--requests",
                "2",
                "--warmup",
                "0",
                "--no-stream",
                "--skip-telemetry",
            ]
        )
        assert code == 0
        assert len(server.requests) == 2
        for body in server.requests:
            assert body["stream"] is False
            assert "stream_options" not in body

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["cells"][0]["n_valid"] == 2

    # Check extra_body=False omits top_k / repetition_penalty / reasoning_effort
    captured: list[dict] = []

    async def fake_send(self, request, **kwargs):
        captured.append(json.loads(request.content))
        resp = httpx.Response(
            200,
            content=(
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode(),
            headers={"content-type": "text/event-stream"},
        )
        resp.request = request
        return resp

    async def _send_once():
        client = StreamClient("http://mock.test/v1", extra_body=False)
        spec = gen_requests(_make_profile(), seed=1, count=1, shape="A")[0]
        payload = PreparedPayload(image_uris=["u0"], video_uri=None, n_images=1)
        old_send = httpx.AsyncClient.send
        httpx.AsyncClient.send = fake_send
        try:
            await client.send(spec, payload, 0.0)
        finally:
            httpx.AsyncClient.send = old_send
            await client.close()

    asyncio.run(_send_once())
    assert len(captured) == 1
    assert "top_k" not in captured[0]
    assert "repetition_penalty" not in captured[0]
    assert "reasoning_effort" not in captured[0]


def test_goodput_ratio_uses_offered_lambda_in_open_loop():
    shape = _make_profile().shapes["A"]
    results = [
        RequestResult(
            request_id=f"r-{i}",
            shape="A",
            scenario="perimeter_intrusion",
            tier="short",
            t_sched=0.0,
            t_send=0.0,
            t_first_token=0.1,
            t_first_content=0.1,
            t_last_token=0.2,
            t_end=0.2,
            usage={"prompt_tokens": 100, "completion_tokens": 10},
            usage_missing=False,
            finish_reason="stop",
            http_status=200,
            error_class=None,
            text_excerpt='{"frame_codes":["101"]}',
            itl={"p50": 0.01, "p95": 0.02, "p99": 0.02, "max": 0.02, "gt_500ms": 0, "gt_1s": 0},
            n_images=1,
            prep_ms=0.0,
            censored=False,
        )
        for i in range(4)
    ]
    outcomes = [GateOutcome(True, True, "pass", None, "") for _ in range(4)]
    summary = summarize_cell(results, outcomes, shape, wall_s=2.0, offered_lambda=4.0)
    assert summary["goodput"] == pytest.approx(2.0)
    assert summary["goodput_ratio"] == pytest.approx(0.5)
    assert summary["itl"]["p95_ms"] == pytest.approx(20.0)
    assert summary["throughput_rps"] == pytest.approx(2.0)
    assert summary["valid_rps"] == pytest.approx(2.0)
    assert summary["output_tps"] == pytest.approx(20.0)
    assert summary["images_per_s"] == pytest.approx(2.0)


async def test_open_loop_sched_lag_excludes_prep_ms():
    class SlowPool:
        def get(self, shape: str, request_id: str) -> PreparedPayload:
            time.sleep(1.1)
            return PreparedPayload(image_uris=["u"], video_uri=None, n_images=1)

    class InstantClient:
        async def send(self, spec: RequestSpec, payload: PreparedPayload, t_sched: float):
            now = time.monotonic()
            return RequestResult(
                request_id=spec.request_id,
                shape=spec.shape,
                scenario=spec.scenario,
                tier=spec.tier,
                t_sched=t_sched,
                t_send=now,
                t_first_token=now,
                t_first_content=now,
                t_last_token=now,
                t_end=now,
                usage={"prompt_tokens": 10, "completion_tokens": 2},
                usage_missing=False,
                finish_reason="stop",
                http_status=200,
                error_class=None,
                text_excerpt="ok",
                itl={"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "gt_500ms": 0, "gt_1s": 0},
                n_images=1,
                prep_ms=0.0,
                censored=False,
            )

    spec = gen_requests(_make_profile(), seed=1, count=1, shape="A")[0]
    run = await run_open_loop(InstantClient(), [spec], SlowPool(), [0.0], "A", max_inflight=4)
    assert run.results[0].prep_ms >= 1000.0
    assert run.flags["client_overloaded"] is False


def test_scorecard_normalizes_across_engines_not_within_engine(tmp_path):
    def _write_run(name: str, engine: str, cap_a: float, cap_c: float) -> Path:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "engine": {"name": engine},
                    "model": "qwen-test",
                    "command": "sweep",
                    "weights": {"A": 0.5, "C-images": 0.5},
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "cells": [
                        {
                            "shape": "A",
                            "concurrency": 1,
                            "n_total": 10,
                            "n_valid": 10,
                            "error_rate": 0.0,
                            "goodput": cap_a,
                            "goodput_ratio": 1.0,
                            "percentiles": {"e2e_ms": {"p50": 100, "p95": 200, "p99": 300}},
                        },
                        {
                            "shape": "C-images",
                            "concurrency": 1,
                            "n_total": 10,
                            "n_valid": 10,
                            "error_rate": 0.0,
                            "goodput": cap_c,
                            "goodput_ratio": 1.0,
                            "percentiles": {"e2e_ms": {"p50": 500, "p95": 800, "p99": 900}},
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return run_dir

    run_fast = _write_run("fast", "fast-eng", 10.0, 2.0)
    run_slow = _write_run("slow", "slow-eng", 5.0, 1.0)
    report_path = render_report([run_fast, run_slow], out_path=tmp_path / "report")
    text = report_path.read_text(encoding="utf-8")
    assert "| 1 | fast-eng | qwen-test | 1.00 | 100.00% |" in text
    assert "| 2 | slow-eng | qwen-test | 0.50 | 100.00% |" in text
    assert "IRIS capacity translation" in text


def test_smoke_skips_unsupported_video_capability(tmp_path):
    profile_path = _write_profile(tmp_path)
    engine_path = tmp_path / "no_video.yaml"
    engine_path.write_text(
        yaml.safe_dump(
            {
                "name": "no-video",
                "display_name": "No Video",
                "default_model": "mock",
                "base_url": "http://127.0.0.1:1/v1",
                "health_url": "http://127.0.0.1:1/health",
                "metrics_url": "http://127.0.0.1:1/metrics",
                "metrics_adapter": "none",
                "capabilities": {
                    "stream_usage": True,
                    "video_url": False,
                    "json_schema": True,
                    "extra_body": True,
                },
                "launch": None,
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "smoke_run"
    with _running_mock([_EXACT_RECIPE]) as (_server, base_url):
        code = main(
            [
                "smoke",
                "--engine",
                str(engine_path),
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--shapes",
                "A,C-video",
                "--gate-calls",
                "2",
                "--skip-telemetry",
            ]
        )
    assert code == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    video_probe = next(p for p in summary["probes"] if p["shape"] == "C-video")
    assert video_probe["unsupported"] == "video_url capability missing"
    assert video_probe["n_total"] == 0
    assert "frame_gate_inconclusive" in summary["gates"]
    assert "A" in summary["gates"]["prompt_tokens_by_shape"]


def test_ramp_uses_tier_mix_and_separates_knee_from_hard_stop(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "ramp_run"
    # Set A p95 bound to 0.02s while keeping request_e2e_s=5.0s and relaxing
    # goodput_ratio for this short Poisson window so only the p95 knee fails.
    custom_yaml = _AUDIT_PROFILE_YAML.replace(
        "request_e2e_s: 2.0\n    sla: {p50: 1.0, p95: 2.0, p99: 4.0}",
        "request_e2e_s: 5.0\n    sla: {p50: 0.01, p95: 0.02, p99: 4.0}",
    ).replace(
        "hard_stop: {p99_s: 15.0, goodput_ratio: 0.85, error_rate: 0.02}",
        "hard_stop: {p99_s: 15.0, goodput_ratio: 0.1, error_rate: 0.02}",
    )
    profile_path.write_text(custom_yaml, encoding="utf-8")
    slow_recipe = {**_EXACT_RECIPE, "delay_ms": 60}
    with _running_mock([slow_recipe]) as (_server, base_url):
        code = main(
            [
                "ramp",
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--shape",
                "A",
                "--rates",
                "4,4",
                "--step-seconds",
                "1.5",
                "--skip-telemetry",
            ]
        )
    # p95 breach marks passed=False without triggering hard-stop exit code 2.
    assert code == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["auto_stop_reason"] is None
    assert len(summary["cells"]) == 2
    assert all(cell["passed"] is False for cell in summary["cells"])
    tiers_seen = {
        json.loads(line)["tier"]
        for line in (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(tiers_seen) >= 2


def test_mixed_computes_hol_interference_ratio(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "mixed_run"
    with _running_mock([_EXACT_RECIPE]) as (_server, base_url):
        code = main(
            [
                "mixed",
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--rates",
                "4",
                "--duration",
                "1.0",
                "--skip-telemetry",
            ]
        )
    assert code == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    mixed = summary["mixed"]
    assert isinstance(mixed["baseline"], dict)
    assert isinstance(mixed["hol_interference_ratio"], float)
    assert mixed["hol_interference_ratio"] > 0.0
    shapes = {cell["shape"]: cell for cell in summary["cells"]}
    assert shapes["A"]["offered_lambda"] == pytest.approx(4.0)
    assert shapes["C-images"]["offered_lambda"] == pytest.approx(2.0)


def test_engine_metrics_sampler_parses_mock_vllm_metrics():
    with _running_mock([], metrics_adapter="vllm") as (_server, base_url):
        metrics_url = base_url.removesuffix("/v1") + "/metrics"
        sampler = EngineMetricsSampler(metrics_url, "vllm")
        sample = sampler.sample()
    assert sample["num_requests_running"] == 1.0
    assert sample["gpu_cache_usage"] == pytest.approx(0.42)
    assert sample["prefix_cache_hit_rate"] == pytest.approx(0.25)
