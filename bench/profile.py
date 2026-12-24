"""Workload profile loading and validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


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


_REQUIRED_KEYS = (
    "shapes",
    "tiers",
    "scenarios",
    "schemas",
    "weights",
    "thresholds",
    "sampling",
    "schedules",
    "seeds",
)
_WEIGHT_TOLERANCE = 1e-3


def _mapping(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise ProfileError(f"{path}: expected a mapping")
    return value


def _required(mapping: dict, key: str, path: str) -> Any:
    if key not in mapping:
        raise ProfileError(f"{path}: missing required key '{key}'")
    return mapping[key]


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileError(f"{path}: expected a non-empty string")
    return value


def _int(value: Any, path: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProfileError(f"{path}: expected an integer")
    if positive and value <= 0:
        raise ProfileError(f"{path}: expected a positive integer")
    return value


def _float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfileError(f"{path}: expected a number")
    return float(value)


def _int_tuple(value: Any, path: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ProfileError(f"{path}: expected a non-empty list of integers")
    return tuple(
        _int(item, f"{path}[{index}]", positive=True)
        for index, item in enumerate(value)
    )


def _parse_tiers(raw: dict) -> dict[str, PromptTier]:
    tiers: dict[str, PromptTier] = {}
    for key, entry in raw.items():
        path = f"tiers.{key}"
        data = _mapping(entry, path)
        target = _int(
            _required(data, "target_tokens", path),
            f"{path}.target_tokens",
            positive=True,
        )
        tiers[str(key)] = PromptTier(name=str(key), target_tokens=target)
    return tiers


def _parse_schemas(raw: dict) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    for key, entry in raw.items():
        path = f"schemas.{key}"
        data = _mapping(entry, path)
        _string(_required(data, "name", path), f"{path}.name")
        strict = _required(data, "strict", path)
        if not isinstance(strict, bool):
            raise ProfileError(f"{path}.strict: expected a boolean")
        schema = _mapping(_required(data, "schema", path), f"{path}.schema")
        if schema.get("type") != "object":
            raise ProfileError(f"{path}.schema.type: expected 'object'")
        _mapping(
            _required(schema, "properties", f"{path}.schema"),
            f"{path}.schema.properties",
        )
        schemas[str(key)] = data
    return schemas


def _parse_resolution(value: Any, path: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ProfileError(f"{path}: expected [width, height]")
    return (
        _int(value[0], f"{path}[0]", positive=True),
        _int(value[1], f"{path}[1]", positive=True),
    )


def _parse_sla(value: Any, path: str) -> dict | None:
    if value is None:
        return None
    data = _mapping(value, path)
    return {
        str(key): _float(item, f"{path}.{key}") for key, item in data.items()
    }


def _parse_shape(
    key: str,
    raw: Any,
    tiers: dict[str, PromptTier],
    schemas: dict[str, dict],
) -> ShapeSpec:
    path = f"shapes.{key}"
    data = _mapping(raw, path)
    tier = _string(_required(data, "tier", path), f"{path}.tier")
    if tier not in tiers:
        raise ProfileError(f"{path}.tier: unknown tier '{tier}'")
    provisional = data.get("provisional", False)
    if not isinstance(provisional, bool):
        raise ProfileError(f"{path}.provisional: expected a boolean")
    schema_key = data.get("schema_key")
    if schema_key is not None:
        schema_key = _string(schema_key, f"{path}.schema_key")
        if schema_key not in schemas:
            raise ProfileError(f"{path}.schema_key: unknown schema '{schema_key}'")
    return ShapeSpec(
        name=_string(data.get("name", key), f"{path}.name"),
        n_images=_int(
            _required(data, "n_images", path),
            f"{path}.n_images",
            positive=True,
        ),
        resolution=_parse_resolution(
            _required(data, "resolution", path), f"{path}.resolution"
        ),
        visual_path=_string(
            _required(data, "visual_path", path), f"{path}.visual_path"
        ),
        tier=tier,
        output_contract=_string(
            _required(data, "output_contract", path), f"{path}.output_contract"
        ),
        max_tokens=_int(
            _required(data, "max_tokens", path),
            f"{path}.max_tokens",
            positive=True,
        ),
        concurrency_gpu=_int_tuple(
            _required(data, "concurrency_gpu", path), f"{path}.concurrency_gpu"
        ),
        concurrency_cpu=_int_tuple(
            _required(data, "concurrency_cpu", path), f"{path}.concurrency_cpu"
        ),
        timeout_s=_float(
            _required(data, "timeout_s", path), f"{path}.timeout_s"
        ),
        request_e2e_s=_float(
            _required(data, "request_e2e_s", path), f"{path}.request_e2e_s"
        ),
        sla=None if provisional else _parse_sla(data.get("sla"), f"{path}.sla"),
        provisional=provisional,
        schema_key=schema_key,
    )


def _parse_weights(raw: dict, shapes: dict[str, ShapeSpec]) -> dict[str, float]:
    has_d_family = any(name.startswith("D") for name in shapes)
    weights: dict[str, float] = {}
    for key, value in raw.items():
        name = str(key)
        if name not in shapes and not (name == "D" and has_d_family):
            raise ProfileError(f"weights.{name}: unknown shape reference")
        weights[name] = _float(value, f"weights.{name}")
    total = sum(weights.values())
    if abs(total - 1.0) > _WEIGHT_TOLERANCE:
        raise ProfileError(
            f"weights: sum must be 1.0 within {_WEIGHT_TOLERANCE}, got {total}"
        )
    return weights


def load_profile(path: str | Path) -> WorkloadProfile:
    profile_path = Path(path)
    try:
        raw_text = profile_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProfileError(f"{profile_path}: cannot read profile: {exc}") from exc
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ProfileError(f"{profile_path}: invalid YAML: {exc}") from exc

    root = _mapping(data, str(profile_path))
    for key in _REQUIRED_KEYS:
        if key not in root:
            raise ProfileError(
                f"{profile_path}: missing required key '{key}'"
            )
    sections = {key: _mapping(root[key], key) for key in _REQUIRED_KEYS}

    tiers = _parse_tiers(sections["tiers"])
    schemas = _parse_schemas(sections["schemas"])
    shapes = {
        str(key): _parse_shape(str(key), value, tiers, schemas)
        for key, value in sections["shapes"].items()
    }
    scenarios = {
        str(key): _mapping(value, f"scenarios.{key}")
        for key, value in sections["scenarios"].items()
    }
    weights = _parse_weights(sections["weights"], shapes)

    return WorkloadProfile(
        path=profile_path,
        shapes=shapes,
        tiers=tiers,
        scenarios=scenarios,
        schemas=schemas,
        weights=weights,
        thresholds=sections["thresholds"],
        sampling=sections["sampling"],
        schedules=sections["schedules"],
        seeds=sections["seeds"],
    )
