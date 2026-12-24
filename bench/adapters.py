"""Engine metrics adapters."""

import re
from collections.abc import Callable

_SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)")

_VLLM_METRICS = {
    "vllm:num_requests_running": "num_requests_running",
    "vllm:num_requests_waiting": "num_requests_waiting",
    "vllm:gpu_cache_usage_perc": "gpu_cache_usage",
    "vllm:num_preemptions_total": "preemptions_total",
}

_SGLANG_METRICS = {
    "sglang:num_running_reqs": "num_requests_running",
    "sglang:num_waiting_reqs": "num_requests_waiting",
    "sglang:token_usage": "gpu_cache_usage",
    "sglang:num_preemptions_total": "preemptions_total",
    "sglang:cache_hit_rate": "prefix_cache_hit_rate",
}


def _parse_prometheus(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _SAMPLE_RE.match(stripped)
        if match is None:
            continue
        name, raw = match.groups()
        if name in values:
            continue
        try:
            values[name] = float(raw)
        except ValueError:
            continue
    return values


def _map_direct(values: dict[str, float], mapping: dict[str, str]) -> dict:
    return {
        target: values[source]
        for source, target in mapping.items()
        if source in values
    }


def _parse_vllm(text: str) -> dict:
    values = _parse_prometheus(text)
    metrics = _map_direct(values, _VLLM_METRICS)
    queries = values.get("vllm:prefix_cache_queries_total")
    hits = values.get("vllm:prefix_cache_hits_total")
    if queries is not None and hits is not None:
        metrics["prefix_cache_hit_rate"] = hits / queries if queries > 0 else 0.0
    return metrics


def _parse_sglang(text: str) -> dict:
    return _map_direct(_parse_prometheus(text), _SGLANG_METRICS)


ADAPTERS: dict[str, Callable[[str], dict]] = {
    "vllm": _parse_vllm,
    "sglang": _parse_sglang,
}


def parse_metrics(adapter: str, text: str) -> dict:
    parser = ADAPTERS.get(adapter)
    return parser(text) if parser is not None else {}
