import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from bench.cli import main
from bench.mock_server import MockScript, create_server

pytestmark = pytest.mark.integration

_EXACT_RECIPE = {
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


def _read_summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_smoke_against_mock_passes_gates(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    with _running_mock([_EXACT_RECIPE]) as (_server, base_url):
        result = main(
            [
                "smoke",
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--gate-calls",
                "5",
            ]
        )
    assert result == 0
    for name in ("manifest.json", "requests.jsonl", "summary.json"):
        assert (run_dir / name).is_file()
    assert _read_jsonl(run_dir / "requests.jsonl")
    gates = _read_summary(run_dir)["gates"]
    assert gates["pass"] is True
    assert gates["frame"]["fail"] == 0
    assert gates["frame"]["pass"] >= 1


def test_smoke_detects_frame_drop(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    drop_recipe = {**_EXACT_RECIPE, "echo": "drop"}
    with _running_mock([drop_recipe]) as (_server, base_url):
        result = main(
            [
                "smoke",
                "--base-url",
                base_url,
                "--model",
                "mock",
                "--profile",
                str(profile_path),
                "--out",
                str(run_dir),
                "--gate-calls",
                "5",
            ]
        )
    assert result == 2
    gates = _read_summary(run_dir)["gates"]
    assert gates["pass"] is False
    assert gates["frame"]["fail"] >= 1


def test_latency_sweep_writes_artifacts(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    with _running_mock([_EXACT_RECIPE]) as (_server, base_url):
        result = main(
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
                "1,2",
                "--requests",
                "4",
                "--warmup",
                "0",
                "--skip-telemetry",
            ]
        )
    assert result == 0
    for name in ("manifest.json", "requests.jsonl", "summary.json"):
        assert (run_dir / name).is_file()
    rows = _read_jsonl(run_dir / "requests.jsonl")
    assert len(rows) == 8
    assert all(row["shape"] == "A" for row in rows)
    assert all(row["valid"] is True for row in rows)
    cells = _read_summary(run_dir)["cells"]
    assert len(cells) == 2
    assert sorted(cell["concurrency"] for cell in cells) == [1, 2]
    assert all(cell["shape"] == "A" for cell in cells)
    assert all(cell["n_total"] == 4 for cell in cells)
    assert all(cell["n_valid"] == 4 for cell in cells)


def test_ramp_auto_stop_against_mock(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    rates = [20, 40, 80]
    timeout_recipe = {"kind": "timeout", "delay_ms": 1000}
    with _running_mock([timeout_recipe]) as (_server, base_url):
        result = main(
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
                ",".join(str(rate) for rate in rates),
                "--step-seconds",
                "0.4",
                "--timeout",
                "0.2",
                "--skip-telemetry",
            ]
        )
    assert result == 2
    summary = _read_summary(run_dir)
    assert summary["auto_stop_reason"]
    assert len(summary["cells"]) < len(rates)
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "requests.jsonl").is_file()


def test_report_generates_markdown(tmp_path):
    profile_path = _write_profile(tmp_path)
    run_dir = tmp_path / "run"
    with _running_mock([_EXACT_RECIPE]) as (_server, base_url):
        sweep_result = main(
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
                "--skip-telemetry",
            ]
        )
    assert sweep_result == 0
    report_dir = tmp_path / "report"
    result = main(["report", str(run_dir), "--out", str(report_dir)])
    assert result == 0
    for name in ("report.md", "summary.csv", "curves.csv"):
        assert (report_dir / name).is_file()
    report_text = (report_dir / "report.md").read_text(encoding="utf-8")
    assert re.search(r"^#+\s+Gates\b", report_text, flags=re.MULTILINE)
    assert "pass" in report_text.lower()
    assert "fail" in report_text.lower()
