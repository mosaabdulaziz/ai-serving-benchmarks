from pathlib import Path

import pytest

from bench.adapters import parse_metrics

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_vllm_metrics_fixture():
    text = (FIXTURES / "vllm_metrics.txt").read_text(encoding="utf-8")
    metrics = parse_metrics("vllm", text)
    assert metrics["num_requests_running"] == 3.0
    assert metrics["num_requests_waiting"] == 2.0
    assert metrics["gpu_cache_usage"] == pytest.approx(0.42)
    assert metrics["preemptions_total"] == 7.0
    assert metrics["prefix_cache_hit_rate"] == pytest.approx(0.75)


def test_parse_sglang_metrics_fixture():
    text = (FIXTURES / "sglang_metrics.txt").read_text(encoding="utf-8")
    metrics = parse_metrics("sglang", text)
    assert metrics["num_requests_running"] == 4.0
    assert metrics["num_requests_waiting"] == 1.0
    assert metrics["gpu_cache_usage"] == pytest.approx(0.35)
    assert metrics["preemptions_total"] == 3.0
    assert metrics["prefix_cache_hit_rate"] == pytest.approx(0.8)


def test_parse_unknown_adapter_returns_empty():
    assert parse_metrics("nonexistent", "vllm:num_requests_running 1.0\n") == {}


def test_missing_metric_keys_ignored():
    text = (
        "# TYPE vllm:num_requests_running gauge\n"
        'vllm:num_requests_running{model_name="m"} 5.0\n'
        "# TYPE vllm:gpu_cache_usage_perc gauge\n"
        'vllm:gpu_cache_usage_perc{model_name="m"} 0.2\n'
    )
    metrics = parse_metrics("vllm", text)
    assert metrics["num_requests_running"] == 5.0
    assert metrics["gpu_cache_usage"] == pytest.approx(0.2)
    assert "num_requests_waiting" not in metrics
    assert "preemptions_total" not in metrics
    assert "prefix_cache_hit_rate" not in metrics
