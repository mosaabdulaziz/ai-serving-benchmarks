"""GPU/host telemetry sampling."""

import asyncio
from pathlib import Path


class GpuSampler:
    def available(self) -> bool:
        raise NotImplementedError

    def sample(self) -> dict:
        raise NotImplementedError


class HostSampler:
    def sample(self) -> dict:
        raise NotImplementedError


def quiet_gpu_check(sampler: GpuSampler, seconds: float = 2.0) -> dict:
    raise NotImplementedError


async def sample_loop(
    samplers: dict,
    path: Path,
    interval_s: float = 1.0,
    stop: asyncio.Event | None = None,
) -> None:
    raise NotImplementedError
