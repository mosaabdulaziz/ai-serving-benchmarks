from pathlib import Path

import pytest
import yaml

from bench.profile import ProfileError, WorkloadProfile, load_profile

IRIS_YAML = Path(__file__).resolve().parents[1] / "profiles" / "iris.yaml"


def _minimal_profile_data() -> dict:
    return {
        "shapes": {
            "A": {
                "name": "A",
                "n_images": 1,
                "resolution": [768, 432],
                "visual_path": "image_url",
                "tier": "short",
                "output_contract": "compact",
                "max_tokens": 160,
                "concurrency_gpu": [1, 4, 8, 16],
                "concurrency_cpu": [1, 2],
                "timeout_s": 30.0,
                "request_e2e_s": 2.0,
                "sla": {"p50": 1.0, "p95": 2.0, "p99": 4.0},
                "provisional": False,
                "schema_key": "compact",
            },
            "E": {
                "name": "E",
                "n_images": 1,
                "resolution": [1600, 900],
                "visual_path": "image_url",
                "tier": "medium",
                "output_contract": "detailed",
                "max_tokens": 512,
                "concurrency_gpu": [1, 4],
                "concurrency_cpu": [1],
                "timeout_s": 30.0,
                "request_e2e_s": 15.0,
                "sla": None,
                "provisional": True,
                "schema_key": "detailed",
            },
        },
        "tiers": {
            "short": {"target_tokens": 400},
            "medium": {"target_tokens": 1400},
            "long": {"target_tokens": 4000},
        },
        "scenarios": {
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
        },
        "schemas": {
            "compact": {
                "name": "compact_verdict",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "verdict": {"type": "string"},
                        "person_count": {"type": "integer"},
                        "frame_codes": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["verdict", "person_count", "frame_codes"],
                    "additionalProperties": False,
                },
            },
            "detailed": {
                "name": "detailed_incident",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "frame_codes": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["summary", "frame_codes"],
                    "additionalProperties": False,
                },
            },
            "arbiter": {
                "name": "arbiter_decision",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["confirm", "reject"]},
                        "confidence": {"type": "number"},
                        "evidence": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["decision", "confidence", "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "weights": {"A": 0.9, "E": 0.1},
        "thresholds": {
            "hard_stop": {"p99_s": 15.0, "goodput_ratio": 0.85, "error_rate": 0.02},
            "degradation": {"p95_s": 2.0, "p50_drift": 0.25},
        },
        "sampling": {
            "temperature": 0.15,
            "top_p": 0.9,
            "top_k": 20,
            "repetition_penalty": 1.05,
            "reasoning_effort": "low",
        },
        "schedules": {
            "ramp": {
                "gpu": [0.5, 1, 2, 4, 6, 8, 12, 16, 24],
                "cpu": [0.05, 0.1, 0.2, 0.5],
            },
            "storm": {"burst_count": 40, "burst_window_s": 4.0},
            "mixed": {"heavy_shape": "C-images", "heavy_every_s": 10.0},
        },
        "seeds": {"default": 1234},
    }


def _dump_profile(tmp_path: Path, data: dict, filename: str = "profile.yaml") -> Path:
    path = tmp_path / filename
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def write_minimal_profile(tmp_path: Path) -> Path:
    return _dump_profile(tmp_path, _minimal_profile_data())


def _contains_rate_set(obj: object, expected: set[float]) -> bool:
    if isinstance(obj, dict):
        return any(_contains_rate_set(value, expected) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        numbers = {float(value) for value in obj if isinstance(value, (int, float))}
        return numbers == expected
    return False


def test_load_minimal_profile_returns_shapes_tiers_scenarios(tmp_path):
    profile = load_profile(write_minimal_profile(tmp_path))
    assert isinstance(profile, WorkloadProfile)
    for name, shape in profile.shapes.items():
        assert shape.name == name
    assert {"A", "E"} <= set(profile.shapes)
    assert set(profile.tiers) == {"short", "medium", "long"}
    assert profile.scenarios


def test_missing_required_key_raises_profile_error(tmp_path):
    data = _minimal_profile_data()
    del data["shapes"]
    path = _dump_profile(tmp_path, data, "missing_shapes.yaml")
    with pytest.raises(ProfileError, match="shapes"):
        load_profile(path)


def test_unknown_shape_reference_in_weights_raises(tmp_path):
    data = _minimal_profile_data()
    data["weights"] = {"A": 0.5, "Z": 0.5}
    path = _dump_profile(tmp_path, data, "unknown_weight_shape.yaml")
    with pytest.raises(ProfileError, match="Z"):
        load_profile(path)


def test_weights_must_sum_to_one_within_tolerance(tmp_path):
    bad = _minimal_profile_data()
    bad["weights"] = {"A": 0.5, "E": 0.4}
    with pytest.raises(ProfileError):
        load_profile(_dump_profile(tmp_path, bad, "bad_weights.yaml"))

    near = _minimal_profile_data()
    near["weights"] = {"A": 0.9000005, "E": 0.0999998}
    profile = load_profile(_dump_profile(tmp_path, near, "near_weights.yaml"))
    assert sum(profile.weights.values()) == pytest.approx(1.0)


def test_provisional_shapes_are_flagged(tmp_path):
    profile = load_profile(write_minimal_profile(tmp_path))
    shape = profile.shapes["E"]
    assert shape.provisional is True
    assert shape.sla is None


def test_tier_targets_readable(tmp_path):
    profile = load_profile(write_minimal_profile(tmp_path))
    assert profile.tiers["short"].target_tokens == 400
    assert profile.tiers["medium"].target_tokens == 1400
    assert profile.tiers["long"].target_tokens == 4000


@pytest.mark.requires_iris_yaml
def test_iris_yaml_conformance():
    if not IRIS_YAML.exists():
        pytest.skip("profiles/iris.yaml not present yet")
    profile = load_profile(IRIS_YAML)

    for name in ("A", "B", "C-video", "C-images", "D16", "D50", "E", "F", "G"):
        assert name in profile.shapes

    a = profile.shapes["A"]
    assert a.max_tokens == 160
    assert a.request_e2e_s == 2.0
    assert a.timeout_s == 30.0
    assert a.resolution == (768, 432)
    assert a.sla is not None
    assert a.sla["p50"] == 1.0
    assert a.sla["p95"] == 2.0
    assert a.sla["p99"] == 4.0

    b = profile.shapes["B"]
    assert b.request_e2e_s == 12.0
    assert b.sla is not None and 8.0 in b.sla.values()

    for name in ("C-video", "C-images"):
        assert profile.shapes[name].request_e2e_s == 4.0
        assert profile.shapes[name].timeout_s == 60.0

    for name in ("D16", "D50"):
        assert profile.shapes[name].request_e2e_s == 30.0

    assert len(profile.scenarios) == 8

    expected_weights = {
        "A": 0.30,
        "C-video": 0.15,
        "C-images": 0.15,
        "B": 0.15,
        "D": 0.10,
        "F": 0.05,
        "E": 0.05,
        "G": 0.05,
    }
    assert set(profile.weights) == set(expected_weights)
    assert profile.weights == pytest.approx(expected_weights)

    assert _contains_rate_set(
        profile.schedules, {0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0}
    )
