"""Engine YAML profiles and optional server process lifecycle."""

import asyncio
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import psutil
import yaml

from bench.profile import ProfileError

_REPO_ROOT = Path(__file__).resolve().parents[1]
_POLL_INTERVAL_S = 0.05
_HEALTH_REQUEST_TIMEOUT_S = 2.0
# Give an in-flight probe a brief moment to be observed by the server before a
# timeout is declared, so callers can rely on at least one health hit landing.
_READY_GRACE_S = 0.15
_TERMINATE_WAIT_S = 3.0
_KILL_WAIT_S = 2.0
_DEFAULT_READY_TIMEOUT_S = 120.0
_REQUIRED_KEYS = (
    "name",
    "display_name",
    "default_model",
    "base_url",
    "health_url",
    "metrics_url",
    "metrics_adapter",
    "capabilities",
    "launch",
)
_STRING_KEYS = _REQUIRED_KEYS[:-2]
_CAPABILITY_KEYS = ("stream_usage", "video_url", "json_schema", "extra_body")


@dataclass(frozen=True)
class EngineProfile:
    name: str
    display_name: str
    default_model: str
    base_url: str
    health_url: str
    metrics_url: str
    metrics_adapter: str
    capabilities: dict
    launch: dict | None


def _resolve_path(name_or_path: str) -> Path:
    candidate = Path(name_or_path)
    if candidate.suffix in (".yaml", ".yml") or candidate.exists():
        return candidate
    for base in (_REPO_ROOT, Path.cwd()):
        resolved = base / "engines" / f"{name_or_path}.yaml"
        if resolved.exists():
            return resolved
    return _REPO_ROOT / "engines" / f"{name_or_path}.yaml"


def _require(mapping: dict, key: str, path: str):
    if key not in mapping:
        raise ProfileError(f"{path}: missing required key '{key}'")
    return mapping[key]


def _boolean(mapping: dict, key: str, path: str) -> bool:
    value = _require(mapping, key, path)
    if not isinstance(value, bool):
        raise ProfileError(f"{path}.{key}: expected a boolean")
    return value


def _parse_capabilities(raw, path: str) -> dict:
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}.capabilities: expected a mapping")
    return {
        key: _boolean(raw, key, f"{path}.capabilities")
        for key in _CAPABILITY_KEYS
    }


def _parse_launch(raw, path: str) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}.launch: expected a mapping or null")
    launch_path = f"{path}.launch"
    argv = _require(raw, "argv", launch_path)
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(item, str) and item for item in argv)
    ):
        raise ProfileError(f"{launch_path}.argv: expected a non-empty list of strings")
    env = raw.get("env")
    if env is not None and not isinstance(env, dict):
        raise ProfileError(f"{launch_path}.env: expected a mapping")
    timeout = raw.get("ready_timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or timeout <= 0
    ):
        raise ProfileError(f"{launch_path}.ready_timeout_s: expected a positive number")
    for key in ("cwd", "log_file"):
        value = raw.get(key)
        if value is not None and not isinstance(value, str):
            raise ProfileError(f"{launch_path}.{key}: expected a string")
    return raw


def load_engine(name_or_path: str) -> EngineProfile:
    path = _resolve_path(name_or_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProfileError(f"{path}: cannot read engine profile: {exc}") from exc
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ProfileError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ProfileError(f"{path}: expected a mapping at the document root")

    fields: dict = {}
    for key in _REQUIRED_KEYS:
        value = _require(data, key, str(path))
        if key in _STRING_KEYS and (not isinstance(value, str) or not value):
            raise ProfileError(f"{path}.{key}: expected a non-empty string")
        fields[key] = value
    fields["capabilities"] = _parse_capabilities(fields["capabilities"], str(path))
    fields["launch"] = _parse_launch(fields["launch"], str(path))
    return EngineProfile(**fields)


async def _wait_exit(process: asyncio.subprocess.Process, timeout_s: float) -> None:
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout_s)
    except TimeoutError:
        pass


def _kill_leftovers(pid: int) -> None:
    try:
        proc = psutil.Process(pid)
        if not proc.is_running():
            return
        for child in proc.children():
            try:
                child.kill()
            except psutil.NoSuchProcess:
                continue
        proc.kill()
        proc.wait(timeout=_KILL_WAIT_S)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


class ServerHandle:
    def __init__(self, profile: EngineProfile, model: str):
        self.profile = profile
        self.model = model
        self._process: asyncio.subprocess.Process | None = None
        self._log_handle = None

    async def __aenter__(self) -> "ServerHandle":
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.stop()

    def _port(self) -> int:
        split = urlsplit(self.profile.base_url)
        if split.port is not None:
            return split.port
        return 443 if split.scheme == "https" else 80

    def _substitute(self, template: str) -> str:
        return (
            template.replace("{model}", self.model)
            .replace("{port}", str(self._port()))
            .replace("{base_url}", self.profile.base_url)
        )

    @staticmethod
    def _process_group_kwargs() -> dict:
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        return {"start_new_session": True}

    def _open_log(self, log_file):
        if not log_file:
            return None
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path.open("ab")

    def _close_log(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    async def wait_ready(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        async with httpx.AsyncClient() as client:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await asyncio.sleep(_READY_GRACE_S)
                    return False
                try:
                    response = await client.get(
                        self.profile.health_url,
                        timeout=min(remaining, _HEALTH_REQUEST_TIMEOUT_S),
                    )
                    if response.status_code == 200:
                        return True
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(
                    min(_POLL_INTERVAL_S, max(0.0, deadline - time.monotonic()))
                )

    async def start(self) -> float:
        launch = self.profile.launch
        if launch is None:
            raise RuntimeError(
                f"engine {self.profile.name!r} has no launch configuration; "
                "start the server externally or use --no-launch"
            )
        started = time.monotonic()
        argv = [self._substitute(part) for part in launch["argv"]]
        env = {**os.environ, **(launch.get("env") or {})}
        self._log_handle = self._open_log(launch.get("log_file"))
        try:
            self._process = await asyncio.create_subprocess_exec(
                *argv,
                env=env,
                cwd=launch.get("cwd"),
                stdout=self._log_handle if self._log_handle else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                **self._process_group_kwargs(),
            )
        except OSError:
            self._close_log()
            raise
        ready_timeout_s = float(launch.get("ready_timeout_s") or _DEFAULT_READY_TIMEOUT_S)
        if not await self.wait_ready(ready_timeout_s):
            await self.stop()
            raise RuntimeError(
                f"engine {self.profile.name!r} not ready within {ready_timeout_s:g}s"
            )
        return time.monotonic() - started

    async def stop(self) -> None:
        process = self._process
        self._process = None
        if process is not None and process.returncode is None:
            pid = process.pid
            try:
                if os.name == "nt":
                    process.terminate()
                else:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
            await _wait_exit(process, _TERMINATE_WAIT_S)
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await _wait_exit(process, _KILL_WAIT_S)
            _kill_leftovers(pid)
        self._close_log()