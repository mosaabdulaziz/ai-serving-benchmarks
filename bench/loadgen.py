"""Closed-loop and open-loop load generators with auto-stop checks."""

import asyncio
import math
import time

from bench.payloads import PayloadPool
from bench.results import CellRun
from bench.types import PreparedPayload, RequestResult, RequestSpec


async def _fetch_payload(
    pool: PayloadPool, shape: str, request_id: str
) -> tuple[PreparedPayload, float]:
    started = time.monotonic()
    payload = await asyncio.to_thread(pool.get, shape, request_id)
    return payload, (time.monotonic() - started) * 1000.0


async def _run_queue(
    client,
    pool: PayloadPool,
    shape: str,
    specs: list[RequestSpec],
    n_workers: int,
) -> list[RequestResult]:
    queue: asyncio.Queue[RequestSpec] = asyncio.Queue()
    for spec in specs:
        queue.put_nowait(spec)
    results: list[RequestResult] = []

    async def worker() -> None:
        while not queue.empty():
            spec = queue.get_nowait()
            t_sched = asyncio.get_running_loop().time()
            payload, prep_ms = await _fetch_payload(pool, shape, spec.request_id)
            result = await client.send(spec, payload, t_sched)
            result.t_sched = t_sched
            result.prep_ms = prep_ms
            results.append(result)

    await asyncio.gather(*(worker() for _ in range(min(n_workers, len(specs)))))
    return results


async def run_closed_loop(
    client,
    specs: list[RequestSpec],
    pool: PayloadPool,
    n_workers: int,
    warmup: int,
    shape: str,
) -> CellRun:
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    if not specs:
        return CellRun([], [], 0.0, {"client_overloaded": False})

    warmup_count = max(0, min(warmup, len(specs)))
    warmup_results: list[RequestResult] = []
    if warmup_count:
        warmup_results = await _run_queue(
            client, pool, shape, specs[:warmup_count], n_workers
        )
    started = time.monotonic()
    results = await _run_queue(
        client, pool, shape, specs[warmup_count:], n_workers
    )
    wall_s = max(0.0, time.monotonic() - started)
    return CellRun(results, warmup_results, wall_s, {"client_overloaded": False})


def _p99(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(0.99 * len(ordered)) - 1]


async def run_open_loop(
    client,
    specs: list[RequestSpec],
    pool: PayloadPool,
    schedule: list[float],
    shape: str,
    max_inflight: int = 64,
) -> CellRun:
    if len(schedule) != len(specs):
        raise ValueError("schedule length must match specs length")
    if not specs:
        return CellRun([], [], 0.0, {"client_overloaded": False})

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    started = time.monotonic()
    in_flight = 0
    peak_in_flight = 0
    lags: list[float] = []

    async def arrival(spec: RequestSpec, offset: float) -> RequestResult:
        nonlocal in_flight, peak_in_flight
        t_sched = t0 + offset
        delay = t_sched - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        lags.append(max(0.0, loop.time() - t_sched))
        payload, prep_ms = await _fetch_payload(pool, shape, spec.request_id)
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            result = await client.send(spec, payload, t_sched)
        finally:
            in_flight -= 1
        result.t_sched = t_sched
        result.prep_ms = prep_ms
        return result

    results = await asyncio.gather(
        *(arrival(spec, offset) for spec, offset in zip(specs, schedule))
    )
    wall_s = max(0.0, time.monotonic() - started)
    overloaded = peak_in_flight > max_inflight or _p99(lags) > 1.0
    return CellRun(list(results), [], wall_s, {"client_overloaded": overloaded})


def auto_stop_check(
    cell_summary: dict,
    thresholds: dict,
    baseline_summary: dict | None = None,
) -> str | None:
    e2e = cell_summary.get("percentiles", {}).get("e2e_ms", {})
    p99_ms = e2e.get("p99")
    p99_limit = thresholds.get("p99_s")
    if p99_ms is not None and p99_limit is not None and p99_ms / 1000.0 > p99_limit:
        return f"p99 {p99_ms / 1000.0:.2f}s > {p99_limit:g}s"

    goodput_ratio = cell_summary.get("goodput_ratio")
    min_ratio = thresholds.get("min_goodput_ratio", thresholds.get("goodput_ratio"))
    if (
        goodput_ratio is not None
        and min_ratio is not None
        and goodput_ratio < min_ratio
    ):
        return f"goodput ratio {goodput_ratio:.3f} < {min_ratio:g}"

    error_rate = cell_summary.get("error_rate")
    max_error = thresholds.get("max_error_rate", thresholds.get("error_rate"))
    if error_rate is not None and max_error is not None and error_rate > max_error:
        return f"error rate {error_rate:.3f} > {max_error:g}"

    if baseline_summary is not None:
        base_p50 = baseline_summary.get("percentiles", {}).get("e2e_ms", {}).get("p50")
        cur_p50 = e2e.get("p50")
        drift_limit = thresholds.get("p50_drift", 0.25)
        if base_p50 and cur_p50 is not None:
            drift = (cur_p50 - base_p50) / base_p50
            if drift > drift_limit:
                return f"p50 drift {drift:.1%} > {drift_limit:.0%}"
    return None


def knee_bracket(step_summaries: list[dict]) -> tuple[float, float] | None:
    last_pass: float | None = None
    for step in step_summaries:
        if step["passed"]:
            last_pass = step["rate"]
        elif last_pass is not None:
            return last_pass, step["rate"]
        else:
            return None
    return None
