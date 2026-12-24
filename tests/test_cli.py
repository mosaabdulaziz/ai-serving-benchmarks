import argparse
import json
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from bench.cli import build_parser, main
from bench.mock_server import MockScript, create_server

_SMOKE_ARGV = ["smoke", "--base-url", "http://127.0.0.1:9/v1", "--model", "mock"]

_FRAME_RECIPE = {
    "kind": "frame_codes",
    "echo": "exact",
    "usage": {"prompt_tokens": 400, "completion_tokens": 12},
    "include_usage": True,
    "finish_reason": "stop",
}

_PROFILE_YAML = """\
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
    n_images: 10
    resolution: [1280, 720]
    visual_path: image_url
    tier: long
    output_contract: detailed
    max_tokens: 512
    concurrency_gpu: [1, 4]
    concurrency_cpu: [1]
    timeout_s: 60.0
    request_e2e_s: 4.0
    sla: {p50: 2.0, p95: 4.0, p99: 6.0}
    provisional: false
    schema_key: detailed
  C-video:
    name: C-video
    n_images: 10
    resolution: [1280, 720]
    visual_path: video_url
    tier: long
    output_contract: detailed
    max_tokens: 512
    concurrency_gpu: [1, 4]
    concurrency_cpu: [1]
    timeout_s: 60.0
    request_e2e_s: 4.0
    sla: {p50: 2.0, p95: 4.0, p99: 6.0}
    provisional: false
    schema_key: detailed
tiers:
  short: {target_tokens: 400}
  medium: {target_tokens: 400}
  long: {target_tokens: 400}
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
  arbiter:
    name: arbiter_decision
    strict: true
    schema:
      type: object
      properties:
        decision: {type: string, enum: [confirm, reject]}
        confidence: {type: number}
        evidence: {type: array, items: {type: string}}
      required: [decision, confidence, evidence]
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
    gpu: [0.5, 1, 2, 4, 6, 8, 12, 16, 24]
    cpu: [0.05, 0.1, 0.2, 0.5]
    tier_mix: {short: 0.3, medium: 0.5, long: 0.2}
  storm: {burst_count: 40, burst_window_s: 4.0}
  mixed: {heavy_shape: C-images, heavy_every_s: 10.0}
seeds:
  default: 1234
"""


def _write_profile(tmp_path: Path) -> Path:
    path = tmp_path / "profile.yaml"
    path.write_text(_PROFILE_YAML, encoding="utf-8")
    return path


def _write_engine(tmp_path: Path, *, video_url: bool, json_schema: bool = True) -> Path:
    path = tmp_path / "engine.yaml"
    data = {
        "name": "mock-engine",
        "display_name": "Mock Engine",
        "default_model": "mock",
        "base_url": "http://127.0.0.1:1/v1",
        "health_url": "http://127.0.0.1:1/health",
        "metrics_url": "http://127.0.0.1:1/metrics",
        "metrics_adapter": "vllm",
        "capabilities": {
            "stream_usage": True,
            "video_url": video_url,
            "json_schema": json_schema,
            "extra_body": True,
        },
        "launch": None,
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@contextmanager
def _running_mock(recipes):
    server = create_server(
        port=0,
        script=MockScript(recipes=list(recipes)),
        metrics_adapter=None,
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


def test_parser_has_all_subcommands(tmp_path):
    parser = build_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    server_flags = ["--base-url", "http://127.0.0.1:8000/v1", "--model", "mock"]
    cases = [
        ["calibrate", *server_flags],
        ["pack", "--dump", str(tmp_path / "pack")],
        ["smoke", *server_flags],
        ["latency", *server_flags],
        ["sweep", *server_flags],
        ["ramp", *server_flags],
        ["storm", *server_flags],
        ["mixed", *server_flags],
        ["soak", *server_flags],
        ["report", str(tmp_path / "run")],
        ["mock-server", "--port", "0"],
    ]
    for argv in cases:
        args = parser.parse_args(argv)
        assert args is not None


def test_common_flags_parse():
    parser = build_parser()
    args = parser.parse_args(
        [
            "sweep",
            "--engine",
            "vllm",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "M",
            "--seed",
            "1234",
            "--shapes",
            "A,C-images",
            "--concurrency",
            "1,4",
            "--variant",
            "schema=off",
            "--variant",
            "visual_format=image_sequence",
            "--launch-arg",
            "--x",
            "--launch-arg",
            "--y",
        ]
    )
    assert args.engine == "vllm"
    assert args.model == "M"
    assert args.seed == 1234
    assert args.variants == {"schema": "off", "visual_format": "image_sequence"}
    assert args.launch_args == ["--x", "--y"]

    ramp = parser.parse_args(
        [
            "ramp",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "M",
            "--rates",
            "0.5,1,2.5",
        ]
    )
    assert ramp.rates == [0.5, 1.0, 2.5]


def test_exit_code_success_is_zero():
    calls = []

    def runner(args):
        calls.append(args)
        return 0

    assert main(_SMOKE_ARGV, runner=runner) == 0
    assert len(calls) == 1


def test_exit_code_two_on_gate_failure():
    assert main(_SMOKE_ARGV, runner=lambda args: 2) == 2


def test_exit_code_one_on_runtime_error(capsys):
    def failing_runner(args):
        raise RuntimeError("engine connection lost")

    assert main(_SMOKE_ARGV, runner=failing_runner) == 1
    err = capsys.readouterr().err
    assert "engine connection lost" in err
    assert "Traceback" not in err

    with pytest.raises(RuntimeError, match="engine connection lost"):
        main(["--debug", *_SMOKE_ARGV], runner=failing_runner)


def test_capability_miss_marks_unsupported(tmp_path):
    profile_path = _write_profile(tmp_path)
    engine_path = _write_engine(tmp_path, video_url=False)
    run_dir = tmp_path / "run"
    with _running_mock([_FRAME_RECIPE]) as (server, base_url):
        result = main(
            [
                "sweep",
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
                "C-video",
                "--concurrency",
                "1",
                "--requests",
                "2",
                "--warmup",
                "0",
                "--skip-telemetry",
            ]
        )
        assert server.requests == []
    assert result == 0
    assert (run_dir / "manifest.json").is_file()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cells = [cell for cell in summary["cells"] if cell.get("shape") == "C-video"]
    assert len(cells) == 1
    assert cells[0]["unsupported"] == "video_url capability missing"
    requests_path = run_dir / "requests.jsonl"
    if requests_path.exists():
        rows = [
            line
            for line in requests_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert rows == []


def test_json_schema_off_omits_response_format(tmp_path):
    profile_path = _write_profile(tmp_path)
    engine_path = _write_engine(tmp_path, video_url=True, json_schema=True)
    run_dir = tmp_path / "run"
    with _running_mock([_FRAME_RECIPE]) as (server, base_url):
        main(
            [
                "sweep",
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
                "A",
                "--concurrency",
                "1",
                "--requests",
                "2",
                "--warmup",
                "0",
                "--variant",
                "schema=off",
                "--skip-telemetry",
            ]
        )
        assert len(server.requests) == 2
        assert all("response_format" not in body for body in server.requests)
