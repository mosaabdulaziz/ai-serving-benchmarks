import re
import statistics
from pathlib import Path

from bench.profile import PromptTier, ShapeSpec, WorkloadProfile
from bench.simulate import (
    gen_requests,
    mixed_schedule,
    poisson_schedule,
    storm_schedule,
)
from bench.types import RequestSpec


def _make_profile() -> WorkloadProfile:
    shapes = {
        "A": ShapeSpec(
            name="A",
            n_images=1,
            resolution=(768, 432),
            visual_path="image_url",
            tier="short",
            output_contract="compact",
            max_tokens=160,
            concurrency_gpu=(1, 4, 8, 16),
            concurrency_cpu=(1, 2),
            timeout_s=30.0,
            request_e2e_s=2.0,
            sla={"p50": 1.0, "p95": 2.0, "p99": 4.0},
            provisional=False,
            schema_key="compact",
        ),
        "C-images": ShapeSpec(
            name="C-images",
            n_images=10,
            resolution=(1280, 720),
            visual_path="image_url",
            tier="long",
            output_contract="detailed",
            max_tokens=512,
            concurrency_gpu=(1, 4),
            concurrency_cpu=(1,),
            timeout_s=60.0,
            request_e2e_s=4.0,
            sla={"p50": 2.0, "p95": 4.0, "p99": 8.0},
            provisional=False,
            schema_key="detailed",
        ),
    }
    tiers = {
        name: PromptTier(name=name, target_tokens=target)
        for name, target in (("short", 400), ("medium", 1400), ("long", 4000))
    }
    scenarios = {
        "perimeter_intrusion": {
            "key": "perimeter_intrusion",
            "zone_rule": "No person may enter the perimeter zone outside business hours.",
            "alert_type": "intrusion",
            "detections": ["person"],
            "chat_question": "Was a person detected in the perimeter zone?",
        },
        "loitering": {
            "key": "loitering",
            "zone_rule": "Loitering longer than 30 seconds is prohibited.",
            "alert_type": "loitering",
            "detections": ["person"],
            "chat_question": "Is anyone loitering near the entrance?",
        },
    }
    schemas = {
        "compact": {"name": "compact_verdict", "strict": True, "schema": {}},
        "detailed": {"name": "detailed_incident", "strict": True, "schema": {}},
    }
    return WorkloadProfile(
        path=Path("profile.yaml"),
        shapes=shapes,
        tiers=tiers,
        scenarios=scenarios,
        schemas=schemas,
        weights={"A": 0.7, "C-images": 0.3},
        thresholds={},
        sampling={
            "temperature": 0.15,
            "top_p": 0.9,
            "top_k": 20,
            "repetition_penalty": 1.05,
            "reasoning_effort": "low",
        },
        schedules={},
        seeds={"default": 1234},
    )


def test_gen_requests_deterministic_same_seed():
    profile = _make_profile()
    first = gen_requests(profile, 1234, 50)
    second = gen_requests(profile, 1234, 50)
    first_fields = [
        (s.request_id, s.seed, s.scenario, s.tier, s.expected_codes) for s in first
    ]
    second_fields = [
        (s.request_id, s.seed, s.scenario, s.tier, s.expected_codes) for s in second
    ]
    assert len(first_fields) == 50
    assert first_fields == second_fields


def test_expected_codes_unique_within_sequence():
    profile = _make_profile()
    specs = gen_requests(profile, 1234, 10, shape="C-images")
    assert specs
    for spec in specs:
        assert isinstance(spec, RequestSpec)
        codes = spec.expected_codes
        assert len(codes) == 10
        assert len(set(codes)) == len(codes)
        assert all(re.fullmatch(r"\d{3}", code) for code in codes)
        numeric = [int(code) for code in codes]
        assert numeric == sorted(numeric)


def test_tier_mix_matches_distribution():
    profile = _make_profile()
    specs = gen_requests(
        profile,
        seed=1234,
        count=1000,
        shape="A",
        tier_mix={"short": 0.3, "medium": 0.5, "long": 0.2},
    )
    total = len(specs)
    assert total == 1000
    for tier, target in {"short": 0.3, "medium": 0.5, "long": 0.2}.items():
        share = sum(1 for spec in specs if spec.tier == tier) / total
        assert abs(share - target) <= 0.05


def test_request_spec_fields_match_shape_defaults():
    profile = _make_profile()
    spec = gen_requests(profile, seed=1234, count=1, shape="A")[0]
    assert spec.max_tokens == 160
    assert spec.timeout_s == 30.0
    assert spec.stream is True
    assert len(spec.image_slots) == 1
    slot = spec.image_slots[0]
    assert (slot[1], slot[2]) == (768, 432)


def test_poisson_schedule_mean_rate():
    times = poisson_schedule(10.0, 60.0, 7)
    expected_count = 10.0 * 60.0
    assert abs(len(times) - expected_count) <= 0.15 * expected_count
    gaps = [b - a for a, b in zip(times, times[1:])]
    mean_gap = statistics.mean(gaps)
    assert 0.08 <= mean_gap <= 0.12
    assert all(0.0 <= t <= 60.0 for t in times)
    assert times == sorted(times)


def test_storm_schedule_burst_within_window():
    times = storm_schedule(
        baseline_rps=1.0, burst_count=40, burst_window_s=4.0, seed=3
    )
    assert len(times) >= 40
    assert times == sorted(times)
    max_in_window = max(
        sum(1 for other in times if start <= other <= start + 4.0) for start in times
    )
    assert max_in_window >= 40


def test_mixed_schedule_contains_both_shapes():
    entries = mixed_schedule(
        rate_a=2.0,
        heavy_shape="C-images",
        heavy_every_s=10.0,
        duration_s=60.0,
        seed=5,
    )
    times = [t for t, _ in entries]
    assert times == sorted(times)
    assert any(shape == "A" for _, shape in entries)
    assert sum(1 for _, shape in entries if shape == "C-images") >= 5
