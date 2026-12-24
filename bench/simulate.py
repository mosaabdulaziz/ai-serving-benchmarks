"""Alarm scenario generation and arrival schedules."""

import random

from bench.profile import WorkloadProfile
from bench.types import RequestSpec


def next_codes(rng: random.Random, n: int) -> list[str]:
    raise NotImplementedError


def gen_requests(
    profile: WorkloadProfile,
    seed: int,
    count: int,
    shape: str | None = None,
    tier_mix: dict[str, float] | None = None,
) -> list[RequestSpec]:
    raise NotImplementedError


def poisson_schedule(rate: float, duration_s: float, seed: int) -> list[float]:
    raise NotImplementedError


def storm_schedule(
    baseline_rps: float, burst_count: int, burst_window_s: float, seed: int
) -> list[float]:
    raise NotImplementedError


def mixed_schedule(
    rate_a: float, heavy_shape: str, heavy_every_s: float, duration_s: float, seed: int
) -> list[tuple[float, str]]:
    raise NotImplementedError
