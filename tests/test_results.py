import json

import pytest

from bench.profile import ShapeSpec
from bench.results import (
    append_jsonl,
    derived_metrics,
    percentile,
    read_jsonl,
    summarize_cell,
    summarize_values,
    write_manifest,
)
from bench.types import GateOutcome, RequestResult


def _make_shape(**overrides) -> ShapeSpec:
    fields = {
        "name": "A",
        "n_images": 1,
        "resolution": (768, 432),
        "visual_path": "image_url",
        "tier": "short",
        "output_contract": "compact",
        "max_tokens": 160,
        "concurrency_gpu": (1, 4, 8, 16),
        "concurrency_cpu": (1, 2),
        "timeout_s": 30.0,
        "request_e2e_s": 2.0,
        "sla": {"p50": 1.0, "p95": 2.0, "p99": 4.0},
        "provisional": False,
        "schema_key": "compact",
    }
    fields.update(overrides)
    return ShapeSpec(**fields)


def _make_result(request_id: str = "r-000001", **overrides) -> RequestResult:
    fields = {
        "request_id": request_id,
        "shape": "A",
        "scenario": "perimeter_intrusion",
        "tier": "short",
        "t_sched": 0.0,
        "t_send": 0.0,
        "t_first_token": 0.5,
        "t_first_content": 0.5,
        "t_last_token": 2.5,
        "t_end": 2.5,
        "usage": {"prompt_tokens": 400, "completion_tokens": 16},
        "usage_missing": False,
        "finish_reason": "stop",
        "http_status": 200,
        "error_class": None,
        "text_excerpt": '{"verdict": "person_detected", "frame_codes": ["107"]}',
        "itl": {"p50": 10.0, "p95": 20.0, "p99": 30.0, "max": 40.0, "gt_500ms": 0, "gt_1s": 0},
        "n_images": 1,
        "prep_ms": 0.0,
        "censored": False,
    }
    fields.update(overrides)
    return RequestResult(**fields)


def _make_outcome(
    *,
    valid: bool = True,
    sla_met: bool = True,
    frame_class: str = "pass",
    error_class: str | None = None,
    reason: str = "",
) -> GateOutcome:
    return GateOutcome(
        valid=valid,
        sla_met=sla_met,
        frame_class=frame_class,
        error_class=error_class,
        reason=reason,
    )


def _timeout_overrides(timeout_s: float = 30.0) -> dict:
    return {
        "t_first_token": None,
        "t_first_content": None,
        "t_last_token": None,
        "t_end": timeout_s,
        "usage": None,
        "usage_missing": True,
        "finish_reason": None,
        "http_status": None,
        "error_class": "timeout",
        "censored": True,
    }


def test_percentile_linear_interpolation():
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert percentile([7.0], 0.95) == pytest.approx(7.0)
    assert percentile([], 0.5) == 0.0


def test_summarize_values_keys():
    summary = summarize_values([10.0, 20.0, 30.0, 40.0])
    assert set(summary) == {"p50", "p90", "p95", "p99", "max", "mean"}
    assert summary["p50"] == pytest.approx(25.0)
    assert summary["max"] == pytest.approx(40.0)
    assert summary["mean"] == pytest.approx(25.0)


def test_derived_metrics():
    result = _make_result(
        t_send=0.0,
        t_first_token=0.5,
        t_first_content=0.5,
        t_last_token=2.5,
        t_end=2.5,
        usage={"prompt_tokens": 1500, "completion_tokens": 201},
    )
    metrics = derived_metrics(result)
    assert set(metrics) == {
        "ttft_ms",
        "ttfc_ms",
        "tpot_ms",
        "e2e_ms",
        "prefill_tps",
        "decode_tps",
    }
    assert metrics["ttft_ms"] == pytest.approx(500.0)
    assert metrics["ttfc_ms"] == pytest.approx(500.0)
    assert metrics["tpot_ms"] == pytest.approx(10.0)
    assert metrics["e2e_ms"] == pytest.approx(2500.0)
    assert metrics["prefill_tps"] == pytest.approx(3000.0)
    assert metrics["decode_tps"] == pytest.approx(100.0)


def test_summarize_cell_valid_only_percentiles():
    shape = _make_shape()
    valid_results = [_make_result(f"r-{i}", t_end=(i + 1) / 10) for i in range(8)]
    timeout_results = [
        _make_result(f"r-{i}", **_timeout_overrides()) for i in range(8, 10)
    ]
    outcomes = [_make_outcome() for _ in range(8)] + [
        _make_outcome(
            valid=False,
            sla_met=False,
            frame_class="n/a",
            error_class="timeout",
            reason="timeout",
        )
        for _ in range(2)
    ]
    summary = summarize_cell(
        valid_results + timeout_results, outcomes, shape, wall_s=10.0
    )
    assert {
        "n_total",
        "n_valid",
        "error_rate",
        "timeout_rate",
        "goodput",
        "goodput_ratio",
        "percentiles",
        "percentiles_censored",
        "flags",
        "error_counts",
    } <= set(summary)
    assert summary["n_total"] == 10
    assert summary["n_valid"] == 8
    assert summary["timeout_rate"] == pytest.approx(0.2)
    assert summary["error_rate"] == pytest.approx(0.2)
    assert summary["error_counts"]["timeout"] == 2
    assert {"e2e_ms", "ttft_ms"} <= set(summary["percentiles"])
    assert set(summary["percentiles"]["e2e_ms"]) == {
        "p50",
        "p90",
        "p95",
        "p99",
        "max",
        "mean",
    }
    assert summary["percentiles"]["e2e_ms"]["p50"] == pytest.approx(450.0)
    assert summary["percentiles"]["e2e_ms"]["p95"] == pytest.approx(765.0)
    assert summary["percentiles"]["e2e_ms"]["max"] == pytest.approx(800.0)
    assert summary["percentiles"]["ttft_ms"]["p50"] == pytest.approx(500.0)
    assert summary["percentiles_censored"]["e2e_ms"]["p99"] == pytest.approx(30000.0)


def test_summarize_cell_goodput():
    shape = _make_shape()
    results = [_make_result(f"r-{i}", t_end=0.5) for i in range(5)] + [
        _make_result(f"r-{i}", t_end=3.0) for i in range(5, 8)
    ]
    outcomes = [_make_outcome(sla_met=True) for _ in range(5)] + [
        _make_outcome(sla_met=False) for _ in range(3)
    ]
    summary = summarize_cell(results, outcomes, shape, wall_s=4.0)
    assert summary["n_total"] == 8
    assert summary["n_valid"] == 8
    assert summary["goodput"] == pytest.approx(1.25)
    assert summary["goodput_ratio"] == pytest.approx(1.25 / (8 / 4.0))


def test_summarize_cell_all_failed_no_division_error():
    shape = _make_shape()
    results = [
        _make_result(
            f"r-{i}",
            t_first_token=None,
            t_first_content=None,
            t_last_token=None,
            t_end=0.05,
            usage=None,
            usage_missing=True,
            finish_reason=None,
            http_status=503,
            error_class="http",
        )
        for i in range(3)
    ]
    outcomes = [
        _make_outcome(
            valid=False,
            sla_met=False,
            frame_class="n/a",
            error_class="http",
            reason="http 503",
        )
        for _ in range(3)
    ]
    summary = summarize_cell(results, outcomes, shape, wall_s=0.0)
    assert summary["n_total"] == 3
    assert summary["n_valid"] == 0
    assert summary["timeout_rate"] == 0.0
    assert summary["error_rate"] == pytest.approx(1.0)
    assert summary["goodput"] == 0.0
    assert summary["goodput_ratio"] == 0.0
    assert summary["percentiles"]["e2e_ms"]["p50"] == 0.0
    assert summary["percentiles"]["e2e_ms"]["max"] == 0.0


def test_summarize_cell_flags():
    shape = _make_shape()
    results = [
        _make_result("r-1", t_end=0.5),
        _make_result("r-2", t_end=0.5, usage=None, usage_missing=True),
        _make_result("r-3", **_timeout_overrides()),
    ]
    outcomes = [
        _make_outcome(),
        _make_outcome(),
        _make_outcome(
            valid=False,
            sla_met=False,
            frame_class="n/a",
            error_class="timeout",
            reason="timeout",
        ),
    ]
    summary = summarize_cell(results, outcomes, shape, wall_s=3.0)
    flags = summary["flags"]
    assert {
        "gpu_contended",
        "client_overloaded",
        "usage_missing",
        "censored_timeouts",
    } <= set(flags)
    assert flags["gpu_contended"] is False
    assert flags["client_overloaded"] is False
    assert flags["usage_missing"] is True
    assert flags["censored_timeouts"]


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "requests.jsonl"
    rows = [
        {"request_id": "r-1", "e2e_ms": 123.5},
        {"request_id": "r-2", "e2e_ms": 0.0, "nested": {"ok": True}},
        {"request_id": "r-3", "error_class": None},
    ]
    for row in rows:
        append_jsonl(path, row)
    assert read_jsonl(path) == rows


def test_write_manifest_includes_required_fields(tmp_path):
    fields = {
        "git_sha": "abc1234",
        "profile_sha256": "0" * 64,
        "seed": 1234,
        "model": "mock-model",
        "base_url": "http://127.0.0.1:9999/v1",
        "command": ["run_bench.py", "smoke"],
        "timestamp": "2026-12-24T00:00:00Z",
        "gpu": None,
        "pool_stats": {"strategy": "full", "count": 3},
    }
    path = write_manifest(tmp_path, **fields)
    assert path.name == "manifest.json"
    assert path.parent == tmp_path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert {
        "git_sha",
        "profile_sha256",
        "seed",
        "model",
        "base_url",
        "command",
        "timestamp",
        "gpu",
        "pool_stats",
    } <= set(manifest)
    for key in (
        "git_sha",
        "profile_sha256",
        "seed",
        "model",
        "base_url",
        "command",
        "pool_stats",
    ):
        assert manifest[key] == fields[key]
    assert manifest["gpu"] is None
    assert isinstance(manifest["timestamp"], str)
