"""GPU/host telemetry sampling."""

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import psutil
import pynvml

from bench.adapters import parse_metrics

_SMI_QUERY = (
    "utilization.gpu,memory.used,memory.total,"
    "clocks.sm,power.draw,temperature.gpu"
)
_SMI_FIELDS = (
    "util_percent",
    "vram_used_mb",
    "vram_total_mb",
    "sm_clock_mhz",
    "power_w",
    "temp_c",
)
_SMI_TIMEOUT_S = 2.0
_QUIET_SAMPLE_INTERVAL_S = 0.25
_CONTENDED_UTIL_PERCENT = 10.0
_NVML_ERRORS = (pynvml.NVMLError, OSError, RuntimeError)


def _nvml_or_none(call):
    try:
        return call()
    except (pynvml.NVMLError, OSError):
        return None


class GpuSampler:
    def __init__(self) -> None:
        self._handle = None
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except _NVML_ERRORS:
            self._handle = None
        self._smi_path = shutil.which("nvidia-smi")

    def available(self) -> bool:
        return self._handle is not None or self._smi_path is not None

    def sample(self) -> dict:
        if self._handle is not None:
            try:
                return self._sample_nvml(self._handle)
            except _NVML_ERRORS:
                pass
        return self._sample_smi()

    def _sample_nvml(self, handle) -> dict:
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        sample = {
            "util_percent": float(util.gpu),
            "vram_used_mb": mem.used / 1_048_576,
            "vram_total_mb": mem.total / 1_048_576,
        }
        clock = _nvml_or_none(
            lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
        )
        if clock is not None:
            sample["sm_clock_mhz"] = float(clock)
        power = _nvml_or_none(lambda: pynvml.nvmlDeviceGetPowerUsage(handle))
        if power is not None:
            sample["power_w"] = power / 1000.0
        temp = _nvml_or_none(
            lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        )
        if temp is not None:
            sample["temp_c"] = float(temp)
        processes = _nvml_or_none(
            lambda: pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        )
        if processes is not None:
            sample["other_compute_apps"] = sum(
                1 for proc in processes if proc.pid != os.getpid()
            )
        return sample

    def _sample_smi(self) -> dict:
        if self._smi_path is None:
            return {}
        try:
            proc = subprocess.run(
                [
                    self._smi_path,
                    f"--query-gpu={_SMI_QUERY}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=_SMI_TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if proc.returncode != 0:
            return {}
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return {}
        parts = [part.strip() for part in lines[0].split(",")]
        if len(parts) != len(_SMI_FIELDS):
            return {}
        sample: dict[str, float] = {}
        for key, raw in zip(_SMI_FIELDS, parts):
            try:
                sample[key] = float(raw)
            except ValueError:
                continue
        return sample


class HostSampler:
    def sample(self) -> dict:
        memory = psutil.virtual_memory()
        return {
            "ram_used_mb": memory.used / 1_048_576,
            "ram_total_mb": memory.total / 1_048_576,
            "cpu_percent": psutil.cpu_percent(interval=None),
        }


class EngineMetricsSampler:
    def __init__(self, metrics_url: str, adapter: str) -> None:
        self.metrics_url = metrics_url
        self.adapter = adapter

    def sample(self) -> dict:
        if not self.metrics_url or self.adapter == "none":
            return {}
        try:
            response = httpx.get(self.metrics_url, timeout=1.0)
        except httpx.HTTPError:
            return {}
        if response.status_code != 200:
            return {}
        return parse_metrics(self.adapter, response.text)


def quiet_gpu_check(sampler: GpuSampler, seconds: float = 2.0) -> dict:
    if not sampler.available():
        return {
            "gpu_contended": False,
            "max_util_percent": 0.0,
            "other_compute_apps": 0,
            "samples": 0,
        }
    samples: list[dict] = []
    deadline = time.monotonic() + seconds
    while True:
        samples.append(sampler.sample())
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(_QUIET_SAMPLE_INTERVAL_S, remaining))
    non_empty = [sample for sample in samples if sample]
    max_util = max(
        (float(sample.get("util_percent", 0.0)) for sample in non_empty),
        default=0.0,
    )
    other_apps = max(
        (int(sample.get("other_compute_apps", 0)) for sample in non_empty),
        default=0,
    )
    return {
        "gpu_contended": max_util > _CONTENDED_UTIL_PERCENT or other_apps > 0,
        "max_util_percent": max_util,
        "other_compute_apps": other_apps,
        "samples": len(non_empty),
    }


async def sample_loop(
    samplers: dict,
    path: Path,
    interval_s: float = 1.0,
    stop: asyncio.Event | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        while True:
            row = {"t": time.time()}
            for name, sampler in samplers.items():
                row[name] = sampler.sample()
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if stop is None:
                await asyncio.sleep(interval_s)
                continue
            if stop.is_set():
                return
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
            except TimeoutError:
                continue
            return
