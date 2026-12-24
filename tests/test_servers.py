import asyncio
import os
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import pytest
import yaml

from bench.profile import ProfileError
from bench.servers import EngineProfile, ServerHandle, load_engine


@contextmanager
def _health_server(statuses: list[int]):
    calls = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status = statuses[min(calls["count"], len(statuses) - 1)]
            calls["count"] += 1
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _engine_profile(health_url: str, launch: dict | None = None) -> EngineProfile:
    return EngineProfile(
        name="test-engine",
        display_name="Test Engine",
        default_model="test-model",
        base_url=health_url.removesuffix("/health"),
        health_url=health_url,
        metrics_url=health_url.removesuffix("/health") + "/metrics",
        metrics_adapter="vllm",
        capabilities={
            "stream_usage": True,
            "video_url": True,
            "json_schema": True,
            "extra_body": True,
        },
        launch=launch,
    )


def _is_running(pid: int) -> bool:
    try:
        return psutil.Process(pid).is_running()
    except psutil.NoSuchProcess:
        return False


def _kill(pid: int) -> None:
    try:
        proc = psutil.Process(pid)
        proc.kill()
        proc.wait(timeout=5)
    except psutil.NoSuchProcess:
        pass


async def _wait_for_pid(path: Path, timeout_s: float = 3.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        await asyncio.sleep(0.02)
    raise AssertionError(f"pid file was not written: {path}")


def test_load_engine_yaml_parses_capabilities(tmp_path):
    path = tmp_path / "vllm.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "vllm",
                "display_name": "vLLM",
                "default_model": "Qwen/Qwen2.5-VL-7B-Instruct",
                "base_url": "http://127.0.0.1:8000/v1",
                "health_url": "http://127.0.0.1:8000/health",
                "metrics_url": "http://127.0.0.1:8000/metrics",
                "metrics_adapter": "vllm",
                "capabilities": {
                    "stream_usage": True,
                    "video_url": True,
                    "json_schema": True,
                    "extra_body": True,
                },
                "launch": None,
            }
        ),
        encoding="utf-8",
    )
    profile = load_engine(str(path))
    assert isinstance(profile, EngineProfile)
    assert profile.name == "vllm"
    assert profile.display_name == "vLLM"
    assert profile.default_model == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert profile.base_url == "http://127.0.0.1:8000/v1"
    assert profile.health_url == "http://127.0.0.1:8000/health"
    assert profile.metrics_url == "http://127.0.0.1:8000/metrics"
    assert profile.metrics_adapter == "vllm"
    assert profile.capabilities == {
        "stream_usage": True,
        "video_url": True,
        "json_schema": True,
        "extra_body": True,
    }
    assert profile.launch is None


def test_load_engine_missing_file_raises(tmp_path):
    with pytest.raises(ProfileError):
        load_engine(str(tmp_path / "no_such_engine.yaml"))


async def test_wait_ready_polls_health_until_200():
    with _health_server([503, 503, 200]) as (port, calls):
        handle = ServerHandle(
            _engine_profile(f"http://127.0.0.1:{port}/health"), "test-model"
        )
        assert await handle.wait_ready(timeout_s=5.0) is True
        assert calls["count"] >= 3


async def test_wait_ready_times_out():
    with _health_server([503]) as (port, calls):
        handle = ServerHandle(
            _engine_profile(f"http://127.0.0.1:{port}/health"), "test-model"
        )
        started = time.monotonic()
        assert await handle.wait_ready(timeout_s=0.3) is False
        assert time.monotonic() - started < 2.0
        assert calls["count"] >= 1


async def test_start_stop_terminates_process(tmp_path):
    pid_file = tmp_path / "server.pid"
    script = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    launch = {
        "argv": [sys.executable, "-c", script],
        "env": dict(os.environ),
        "cwd": str(tmp_path),
        "ready_timeout_s": 5.0,
        "log_file": str(tmp_path / "server.log"),
    }
    with _health_server([200]) as (port, _calls):
        handle = ServerHandle(
            _engine_profile(f"http://127.0.0.1:{port}/health", launch), "test-model"
        )
        started = False
        stopped = False
        pid = None
        try:
            cold = await handle.start()
            started = True
            assert cold >= 0.0
            pid = await _wait_for_pid(pid_file)
            assert _is_running(pid)
            await handle.stop()
            stopped = True
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and _is_running(pid):
                await asyncio.sleep(0.05)
            assert not _is_running(pid)
        finally:
            try:
                if started and not stopped:
                    await handle.stop()
            finally:
                if pid is not None and _is_running(pid):
                    _kill(pid)
