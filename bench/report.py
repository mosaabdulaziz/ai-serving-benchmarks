"""Markdown report, CSV curves and tier scorecard."""

from pathlib import Path


def render_report(
    run_dirs: list[Path],
    out_path: Path | None = None,
    weights_override: dict[str, float] | None = None,
) -> Path:
    raise NotImplementedError
