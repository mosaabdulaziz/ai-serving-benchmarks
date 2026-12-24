import asyncio
import json
import shutil
import subprocess

import pynvml

from bench.telemetry import GpuSampler, HostSampler, quiet_gpu_check, sample_loop


class _StubSampler:
    def __init__(self, sample: dict):
        self._sample = sample

    def available(self) -> bool:
        return True

    def sample(self) -> dict:
        return dict(self._sample)


def test_host_sampler_fields():
    sample = HostSampler().sample()
    assert sample["ram_used_mb"] >= 0
    assert sample["ram_total_mb"] >= 0
    assert sample["cpu_percent"] >= 0


def test_gpu_sampler_graceful_without_nvml(monkeypatch):
    def _nvml_unavailable(*args, **kwargs):
        raise RuntimeError("NVML unavailable in test")

    def _smi_unavailable(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi unavailable in test")

    monkeypatch.setattr(pynvml, "nvmlInit", _nvml_unavailable)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(subprocess, "run", _smi_unavailable)
    monkeypatch.setattr(subprocess, "check_output", _smi_unavailable)
    monkeypatch.setattr(subprocess, "Popen", _smi_unavailable)

    sampler = GpuSampler()
    assert sampler.available() is False
    assert sampler.sample() == {}


def test_quiet_gpu_check_flags_contended():
    busy = quiet_gpu_check(
        _StubSampler({"util_percent": 80.0, "vram_used_mb": 2048.0, "vram_total_mb": 8192.0}),
        seconds=0.05,
    )
    assert busy["gpu_contended"] is True

    idle = quiet_gpu_check(
        _StubSampler({"util_percent": 0.0, "vram_used_mb": 512.0, "vram_total_mb": 8192.0}),
        seconds=0.05,
    )
    assert idle["gpu_contended"] is False


async def test_sample_loop_writes_jsonl(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    stop = asyncio.Event()
    asyncio.get_running_loop().call_later(0.15, stop.set)
    await sample_loop(
        {
            "gpu": _StubSampler({"util_percent": 5.0}),
            "host": _StubSampler({"ram_used_mb": 1000.0}),
        },
        path,
        interval_s=0.05,
        stop=stop,
    )
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 1
    assert {"t", "gpu", "host"} <= set(rows[0].keys())
