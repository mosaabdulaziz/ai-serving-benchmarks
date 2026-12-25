"""Alarm scenario generation and arrival schedules."""

import random
from datetime import datetime, timedelta, timezone

from bench.profile import ShapeSpec, WorkloadProfile
from bench.textgen import Calibration, dynamic_suffix, static_prefix_calibrated
from bench.types import RequestSpec, frame_codes_for_request

_SAMPLING_DEFAULTS = {
    "temperature": 0.15,
    "top_p": 0.9,
    "top_k": 20,
    "repetition_penalty": 1.05,
    "reasoning_effort": "low",
}


def next_codes(rng: random.Random, n: int) -> list[str]:
    if n < 0 or n > 1000:
        raise ValueError(f"cannot draw {n} unique frame codes from 000-999")
    values = sorted(rng.sample(range(1000), n))
    return [f"{value:03d}" for value in values]


def _resolve_shape_name(profile: WorkloadProfile, name: str) -> str:
    if name in profile.shapes:
        return name
    if name == "D":
        for candidate in ("D16", "D50"):
            if candidate in profile.shapes:
                return candidate
    raise ValueError(f"unknown shape {name!r} in profile weights")


def _select_shape(profile: WorkloadProfile, rng: random.Random) -> ShapeSpec:
    names: list[str] = []
    weights: list[float] = []
    for raw_name, weight in profile.weights.items():
        name = _resolve_shape_name(profile, raw_name)
        if weight < 0:
            raise ValueError(f"negative weight for shape {raw_name!r}")
        names.append(name)
        weights.append(weight)
    if not names or sum(weights) <= 0:
        raise ValueError("profile weights must include a positive shape weight")
    selected = rng.choices(names, weights=weights, k=1)[0]
    return profile.shapes[selected]


def _select_scenario(
    profile: WorkloadProfile, rng: random.Random
) -> tuple[str, dict]:
    keys = sorted(profile.scenarios)
    if not keys:
        raise ValueError("profile scenarios are empty")
    key = rng.choice(keys)
    return key, profile.scenarios[key]


def _select_tier(
    profile: WorkloadProfile,
    shape: ShapeSpec,
    rng: random.Random,
    tier_mix: dict[str, float] | None,
) -> str:
    if tier_mix is None:
        if shape.tier in profile.tiers:
            return shape.tier
        if not profile.tiers:
            raise ValueError("profile tiers are empty")
        return next(iter(profile.tiers))
    if not tier_mix:
        raise ValueError("tier_mix is empty")
    names = sorted(tier_mix)
    weights: list[float] = []
    for name in names:
        if name not in profile.tiers:
            raise ValueError(f"unknown tier {name!r} in tier_mix")
        weight = tier_mix[name]
        if weight < 0:
            raise ValueError(f"negative weight for tier {name!r}")
        weights.append(weight)
    if sum(weights) <= 0:
        raise ValueError("tier_mix weights must sum to a positive value")
    return rng.choices(names, weights=weights, k=1)[0]


def _camera_plan(shape: ShapeSpec, rng: random.Random) -> tuple[str, list[str]]:
    is_chat = shape.name.startswith("D")
    camera_count = max(1, min(4, shape.n_images) if is_chat else 1)
    cameras = [
        f"cam-{value:02d}" for value in rng.sample(range(1, 100), camera_count)
    ]
    if not is_chat or shape.n_images <= 0:
        return cameras[0], []
    base, extra = divmod(shape.n_images, camera_count)
    headers: list[str] = []
    start = 0
    for index, camera in enumerate(cameras):
        count = base + (1 if index < extra else 0)
        headers.append(f"Camera {camera}: frames {start}-{start + count - 1}")
        start += count
    return cameras[0], headers


def _synthetic_clock(rng: random.Random) -> str:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    moment = base + timedelta(seconds=rng.randrange(7 * 24 * 60 * 60))
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sampling_fields(profile: WorkloadProfile, shape: ShapeSpec) -> dict:
    sampling = profile.sampling or {}
    default_temperature = (
        0.0 if shape.output_contract == "arbiter" else _SAMPLING_DEFAULTS["temperature"]
    )
    temperature_key = (
        "arbiter_temperature" if shape.output_contract == "arbiter" else "temperature"
    )
    return {
        "temperature": sampling.get(temperature_key, default_temperature),
        "top_p": sampling.get("top_p", _SAMPLING_DEFAULTS["top_p"]),
        "top_k": sampling.get("top_k", _SAMPLING_DEFAULTS["top_k"]),
        "repetition_penalty": sampling.get(
            "repetition_penalty", _SAMPLING_DEFAULTS["repetition_penalty"]
        ),
        "reasoning_effort": sampling.get(
            "reasoning_effort", _SAMPLING_DEFAULTS["reasoning_effort"]
        ),
    }


def _image_slots(shape: ShapeSpec) -> list[tuple[int, int, int, str]]:
    if shape.visual_path == "video_url":
        role = "video"
    elif shape.name == "B" or shape.output_contract == "arbiter":
        role = "crop"
    else:
        role = "frame"
    width, height = shape.resolution
    return [(index, width, height, role) for index in range(shape.n_images)]


def gen_requests(
    profile: WorkloadProfile,
    seed: int,
    count: int,
    shape: str | None = None,
    tier_mix: dict[str, float] | None = None,
    calibration: Calibration | None = None,
) -> list[RequestSpec]:
    if count < 0:
        raise ValueError("count must be non-negative")
    if shape is not None and shape not in profile.shapes:
        raise ValueError(f"unknown shape {shape!r}")
    rng = random.Random(seed)
    specs: list[RequestSpec] = []
    for index in range(1, count + 1):
        selected = (
            profile.shapes[shape] if shape is not None else _select_shape(profile, rng)
        )
        scenario_key, scenario = _select_scenario(profile, rng)
        tier_name = _select_tier(profile, selected, rng, tier_mix)
        request_id = f"r-{index:06d}"
        expected_codes = frame_codes_for_request(
            selected.name, request_id, selected.n_images
        )
        camera, headers = _camera_plan(selected, rng)
        clock = _synthetic_clock(rng)
        suffix = dynamic_suffix(scenario, camera, clock)
        markers = f"__shape:{selected.name}__ __codes:{','.join(expected_codes)}__"
        system_prompt = static_prefix_calibrated(
            tier_name, profile.tiers[tier_name], calibration
        )
        sampling = _sampling_fields(profile, selected)
        request_seed = rng.randrange(1, 2**31)
        specs.append(
            RequestSpec(
                request_id=request_id,
                shape=selected.name,
                scenario=scenario_key,
                tier=tier_name,
                seed=request_seed,
                expected_codes=expected_codes,
                payload_refs=[
                    f"{selected.name}-frame-{frame}"
                    for frame in range(selected.n_images)
                ],
                text_blocks=[system_prompt, *headers, f"{suffix}\n{markers}"],
                image_slots=_image_slots(selected),
                max_tokens=selected.max_tokens,
                temperature=sampling["temperature"],
                top_p=sampling["top_p"],
                top_k=sampling["top_k"],
                repetition_penalty=sampling["repetition_penalty"],
                reasoning_effort=sampling["reasoning_effort"],
                schema_key=selected.schema_key,
                stream=True,
                timeout_s=selected.timeout_s,
            )
        )
    return specs


def poisson_schedule(rate: float, duration_s: float, seed: int) -> list[float]:
    if rate <= 0:
        raise ValueError("rate must be positive")
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    rng = random.Random(seed)
    times: list[float] = []
    offset = 0.0
    while True:
        offset += rng.expovariate(rate)
        if offset > duration_s:
            break
        times.append(offset)
    return times


def storm_schedule(
    baseline_rps: float, burst_count: int, burst_window_s: float, seed: int
) -> list[float]:
    if baseline_rps < 0:
        raise ValueError("baseline_rps must be non-negative")
    if burst_count < 0:
        raise ValueError("burst_count must be non-negative")
    if burst_window_s < 0:
        raise ValueError("burst_window_s must be non-negative")
    duration_s = max(60.0, 2.0 * burst_window_s)
    baseline = (
        poisson_schedule(baseline_rps, duration_s, seed) if baseline_rps > 0 else []
    )
    burst_rng = random.Random(seed + 1)
    burst = [burst_rng.uniform(0.0, burst_window_s) for _ in range(burst_count)]
    return sorted(baseline + burst)


def mixed_schedule(
    rate_a: float, heavy_shape: str, heavy_every_s: float, duration_s: float, seed: int
) -> list[tuple[float, str]]:
    if rate_a < 0:
        raise ValueError("rate_a must be non-negative")
    if heavy_every_s <= 0:
        raise ValueError("heavy_every_s must be positive")
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    if not heavy_shape:
        raise ValueError("heavy_shape must be non-empty")
    a_arrivals = (
        poisson_schedule(rate_a, duration_s, seed) if rate_a > 0 else []
    )
    heavy_arrivals: list[float] = []
    step = 0
    while step * heavy_every_s <= duration_s:
        heavy_arrivals.append(step * heavy_every_s)
        step += 1
    entries = [(t, "A") for t in a_arrivals]
    entries.extend((t, heavy_shape) for t in heavy_arrivals)
    entries.sort(key=lambda entry: (entry[0], entry[1]))
    return entries
