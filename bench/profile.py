"""Workload profile loading and validation."""

from dataclasses import dataclass
from pathlib import Path


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTier:
    name: str
    target_tokens: int


@dataclass(frozen=True)
class ShapeSpec:
    name: str
    n_images: int
    resolution: tuple[int, int]
    visual_path: str
    tier: str
    output_contract: str
    max_tokens: int
    concurrency_gpu: tuple[int, ...]
    concurrency_cpu: tuple[int, ...]
    timeout_s: float
    request_e2e_s: float
    sla: dict | None
    provisional: bool
    schema_key: str | None


@dataclass(frozen=True)
class WorkloadProfile:
    path: Path
    shapes: dict[str, ShapeSpec]
    tiers: dict[str, PromptTier]
    scenarios: dict[str, dict]
    schemas: dict[str, dict]
    weights: dict[str, float]
    thresholds: dict
    sampling: dict
    schedules: dict
    seeds: dict


def load_profile(path: str | Path) -> WorkloadProfile:
    raise NotImplementedError
