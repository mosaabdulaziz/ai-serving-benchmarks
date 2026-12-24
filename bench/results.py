"""Result records, aggregation, manifests and JSONL storage."""

from dataclasses import dataclass
from pathlib import Path

from bench.profile import ShapeSpec
from bench.types import GateOutcome, RequestResult


@dataclass
class CellRun:
    results: list[RequestResult]
    warmup_results: list[RequestResult]
    wall_s: float
    flags: dict


def percentile(values: list[float], p: float) -> float:
    raise NotImplementedError


def summarize_values(values: list[float]) -> dict:
    raise NotImplementedError


def derived_metrics(r: RequestResult) -> dict:
    raise NotImplementedError


def summarize_cell(
    results: list[RequestResult],
    outcomes: list[GateOutcome],
    shape: ShapeSpec,
    wall_s: float,
    offered_lambda: float | None = None,
) -> dict:
    raise NotImplementedError


def append_jsonl(path: Path, row: dict) -> None:
    raise NotImplementedError


def read_jsonl(path: Path) -> list[dict]:
    raise NotImplementedError


def write_manifest(run_dir: Path, **fields) -> Path:
    raise NotImplementedError
