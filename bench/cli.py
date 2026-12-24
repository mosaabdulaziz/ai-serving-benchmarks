"""Command-line interface and suite orchestration."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    raise NotImplementedError


def main(argv: list[str] | None = None, runner=None) -> int:
    raise NotImplementedError
