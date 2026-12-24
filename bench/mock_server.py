"""Stdlib mock OpenAI-compatible SSE server for local development and tests."""

from dataclasses import dataclass


@dataclass
class MockScript:
    recipes: list[dict]


def create_server(
    port: int,
    script: MockScript | None = None,
    metrics_adapter: str | None = None,
):
    raise NotImplementedError


def serve(port: int, script: MockScript | None = None) -> None:
    raise NotImplementedError
