"""Synthetic surveillance prompt corpus and length calibration."""

from dataclasses import dataclass
from pathlib import Path

from bench.profile import PromptTier


@dataclass(frozen=True)
class Calibration:
    model_slug: str
    tokens_per_filler_sentence: float
    measured: dict[str, int]
    created_utc: str


FILLER_SENTENCES: list[str] = []
INSTRUCTION_BANK: dict[str, list[str]] = {}


def static_prefix(tier_name: str, tier: PromptTier) -> str:
    raise NotImplementedError


def dynamic_suffix(scenario: dict, camera: str, clock: str) -> str:
    raise NotImplementedError


def render_system_prompt(
    tier_name: str, scenario: dict, calibration: Calibration | None
) -> str:
    raise NotImplementedError


def heuristic_scale(target_tokens: int) -> int:
    raise NotImplementedError


def load_calibration(path: Path) -> Calibration | None:
    raise NotImplementedError


def save_calibration(path: Path, cal: Calibration) -> None:
    raise NotImplementedError
