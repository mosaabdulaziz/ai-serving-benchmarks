"""Closed-loop and open-loop load generators with auto-stop checks."""

from bench.payloads import PayloadPool
from bench.results import CellRun
from bench.types import RequestSpec


async def run_closed_loop(
    client,
    specs: list[RequestSpec],
    pool: PayloadPool,
    n_workers: int,
    warmup: int,
    shape: str,
) -> CellRun:
    raise NotImplementedError


async def run_open_loop(
    client,
    specs: list[RequestSpec],
    pool: PayloadPool,
    schedule: list[float],
    shape: str,
    max_inflight: int = 64,
) -> CellRun:
    raise NotImplementedError


def auto_stop_check(
    cell_summary: dict,
    thresholds: dict,
    baseline_summary: dict | None = None,
) -> str | None:
    raise NotImplementedError


def knee_bracket(step_summaries: list[dict]) -> tuple[float, float] | None:
    raise NotImplementedError
