"""Engine metrics adapters."""

from collections.abc import Callable


ADAPTERS: dict[str, Callable[[str], dict]] = {}


def parse_metrics(adapter: str, text: str) -> dict:
    raise NotImplementedError
