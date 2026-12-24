"""Engine YAML profiles and optional server process lifecycle."""

from dataclasses import dataclass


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


def load_engine(name_or_path: str) -> EngineProfile:
    raise NotImplementedError


class ServerHandle:
    def __init__(self, profile: EngineProfile, model: str):
        self.profile = profile
        self.model = model

    async def start(self) -> float:
        raise NotImplementedError

    async def wait_ready(self, timeout_s: float) -> bool:
        raise NotImplementedError

    async def stop(self) -> None:
        raise NotImplementedError
