"""Result records, aggregation, manifests and JSONL storage."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.profile import ShapeSpec
from bench.types import GateOutcome, RequestResult

_SUMMARY_KEYS = ("p50", "p90", "p95", "p99", "max", "mean")
_DERIVED_KEYS = ("ttft_ms", "ttfc_ms", "tpot_ms", "e2e_ms", "prefill_tps", "decode_tps")


@dataclass
class CellRun:
    results: list[RequestResult]
    warmup_results: list[RequestResult]
    wall_s: float
    flags: dict


def percentile(values: list[float], p: float) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.percentile(values, p * 100.0, method="linear"))


def summarize_values(values: list[float]) -> dict:
    if len(values) == 0:
        return {key: 0.0 for key in _SUMMARY_KEYS}
    return {
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": float(max(values)),
        "mean": float(np.mean(values)),
    }


def _elapsed(end: float | None, start: float | None) -> float | None:
    if end is None or start is None:
        return None
    return end - start


def derived_metrics(r: RequestResult) -> dict:
    ttft_s = _elapsed(r.t_first_token, r.t_send)
    ttfc_s = _elapsed(r.t_first_content, r.t_send)
    decode_span = _elapsed(r.t_last_token, r.t_first_token)

    usage = r.usage or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")

    tpot_ms = 0.0
    decode_tps = 0.0
    if (
        completion_tokens is not None
        and completion_tokens >= 2
        and decode_span is not None
        and decode_span > 0
    ):
        tpot_ms = decode_span / (completion_tokens - 1) * 1000.0
        decode_tps = (completion_tokens - 1) / decode_span

    prefill_tps = 0.0
    if prompt_tokens is not None and ttft_s is not None and ttft_s > 0:
        prefill_tps = prompt_tokens / ttft_s

    return {
        "ttft_ms": ttft_s * 1000.0 if ttft_s is not None else 0.0,
        "ttfc_ms": ttfc_s * 1000.0 if ttfc_s is not None else 0.0,
        "tpot_ms": tpot_ms,
        "e2e_ms": (r.t_end - r.t_send) * 1000.0,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
    }


def _error_class(result: RequestResult, outcome: GateOutcome) -> str | None:
    if outcome.valid:
        return None
    return outcome.error_class or result.error_class


def _percentile_table(results: list[RequestResult]) -> dict:
    metrics = [derived_metrics(result) for result in results]
    return {
        key: summarize_values([m[key] for m in metrics])
        for key in _DERIVED_KEYS
    }


def summarize_cell(
    results: list[RequestResult],
    outcomes: list[GateOutcome],
    shape: ShapeSpec,
    wall_s: float,
    offered_lambda: float | None = None,
) -> dict:
    if len(results) != len(outcomes):
        raise ValueError(
            f"results/outcomes length mismatch: {len(results)} != {len(outcomes)}"
        )
    pairs = list(zip(results, outcomes))
    n_total = len(pairs)
    n_valid = sum(1 for outcome in outcomes if outcome.valid)

    error_counts: dict[str, int] = {}
    for result, outcome in pairs:
        error_class = _error_class(result, outcome)
        if error_class:
            error_counts[error_class] = error_counts.get(error_class, 0) + 1

    n_sla_met = sum(1 for outcome in outcomes if outcome.valid and outcome.sla_met)
    goodput = n_sla_met / wall_s if wall_s > 0 else 0.0
    if offered_lambda is not None and offered_lambda > 0:
        goodput_ratio = goodput / offered_lambda
    else:
        goodput_ratio = (
            goodput / (n_total / wall_s) if wall_s > 0 and n_total > 0 else 0.0
        )

    timeout_count = error_counts.get("timeout", 0)
    censored_timeouts = sum(
        1
        for result, outcome in pairs
        if result.censored or _error_class(result, outcome) == "timeout"
    )
    valid_results = [result for result, outcome in pairs if outcome.valid]
    total_output_tokens = sum(
        int((r.usage or {}).get("completion_tokens") or 0) for r in valid_results
    )
    total_prompt_tokens = sum(
        int((r.usage or {}).get("prompt_tokens") or 0) for r in valid_results
    )
    total_images = sum(r.n_images for r in valid_results)
    itl_summary = {
        "p95_ms": max(
            (float((r.itl or {}).get("p95", 0.0)) * 1000.0 for r in valid_results),
            default=0.0,
        ),
        "max_stall_ms": max(
            (float((r.itl or {}).get("max", 0.0)) * 1000.0 for r in valid_results),
            default=0.0,
        ),
        "stalls_gt_500ms": sum(
            int((r.itl or {}).get("gt_500ms", 0)) for r in valid_results
        ),
        "stalls_gt_1s": sum(
            int((r.itl or {}).get("gt_1s", 0)) for r in valid_results
        ),
    }

    return {
        "shape": shape.name,
        "wall_s": wall_s,
        "offered_lambda": offered_lambda,
        "n_total": n_total,
        "n_valid": n_valid,
        "error_rate": (n_total - n_valid) / n_total if n_total > 0 else 0.0,
        "timeout_rate": timeout_count / n_total if n_total > 0 else 0.0,
        "throughput_rps": n_total / wall_s if wall_s > 0 else 0.0,
        "valid_rps": n_valid / wall_s if wall_s > 0 else 0.0,
        "output_tps": total_output_tokens / wall_s if wall_s > 0 else 0.0,
        "prefill_tps": total_prompt_tokens / wall_s if wall_s > 0 else 0.0,
        "images_per_s": total_images / wall_s if wall_s > 0 else 0.0,
        "goodput": goodput,
        "goodput_ratio": goodput_ratio,
        "percentiles": _percentile_table(valid_results),
        "percentiles_censored": _percentile_table(results),
        "itl": itl_summary,
        "error_counts": error_counts,
        "flags": {
            "gpu_contended": False,
            "client_overloaded": False,
            "usage_missing": any(result.usage_missing for result in results),
            "censored_timeouts": censored_timeouts,
        },
    }


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_manifest(run_dir: Path, **fields) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    path.write_text(
        json.dumps(fields, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path
