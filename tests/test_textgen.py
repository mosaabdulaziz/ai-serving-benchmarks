from bench.profile import PromptTier
from bench.textgen import (
    Calibration,
    dynamic_suffix,
    heuristic_scale,
    load_calibration,
    render_system_prompt,
    save_calibration,
    static_prefix,
)


def _scenario(
    key: str, zone_rule: str, alert_type: str, detections: list[str]
) -> dict:
    return {
        "key": key,
        "zone_rule": zone_rule,
        "alert_type": alert_type,
        "detections": detections,
        "chat_question": "Was a person detected in the restricted zone?",
    }


def _calibration(tokens_per_filler_sentence: float) -> Calibration:
    return Calibration(
        model_slug="test-model",
        tokens_per_filler_sentence=tokens_per_filler_sentence,
        measured={"short": 400, "medium": 1400, "long": 4000},
        created_utc="2026-12-24T00:00:00Z",
    )


def test_static_prefix_identical_per_tier():
    short = PromptTier(name="short", target_tokens=400)
    medium = PromptTier(name="medium", target_tokens=1400)
    first = static_prefix("medium", medium)
    second = static_prefix("medium", medium)
    assert first
    assert first == second
    assert first != static_prefix("short", short)


def test_filler_scaling_deterministic():
    scenario = _scenario(
        "perimeter_intrusion",
        "No person may enter the perimeter zone outside business hours.",
        "intrusion",
        ["person", "vehicle"],
    )
    calibration = _calibration(8.0)
    first = render_system_prompt("long", scenario, calibration)
    second = render_system_prompt("long", scenario, calibration)
    assert first
    assert first == second


def test_dynamic_suffix_varies_by_scenario():
    scenario_a = _scenario(
        "perimeter_intrusion",
        "No person may enter the perimeter zone outside business hours.",
        "intrusion",
        ["person", "vehicle"],
    )
    scenario_b = _scenario(
        "loitering",
        "Loitering longer than 30 seconds is prohibited.",
        "loitering",
        ["person"],
    )
    suffix_a = dynamic_suffix(scenario_a, "cam-north-01", "2026-12-24T10:00:00Z")
    suffix_b = dynamic_suffix(scenario_b, "cam-south-02", "2026-12-24T10:00:00Z")
    assert suffix_a != suffix_b
    assert "cam-north-01" in suffix_a
    assert scenario_a["zone_rule"] in suffix_a
    assert scenario_a["alert_type"] in suffix_a
    assert "person" in suffix_a
    assert "vehicle" in suffix_a
    assert "cam-south-02" in suffix_b
    assert scenario_b["zone_rule"] in suffix_b
    assert scenario_b["alert_type"] in suffix_b
    assert "person" in suffix_b


def test_rendered_prompt_contains_scenario_slots():
    scenario = _scenario(
        "perimeter_intrusion",
        "No person may enter the perimeter zone outside business hours.",
        "intrusion",
        ["person"],
    )
    rendered = render_system_prompt("medium", scenario, None)
    assert scenario["zone_rule"] in rendered
    assert scenario["alert_type"] in rendered


def test_heuristic_scale_chars_per_token():
    assert heuristic_scale(400) == 1600


def test_calibration_roundtrip(tmp_path):
    calibration = _calibration(6.5)
    path = tmp_path / "calibration.json"
    save_calibration(path, calibration)
    assert load_calibration(path) == calibration
    assert load_calibration(tmp_path / "missing.json") is None


def test_calibration_controls_filler_length():
    scenario = _scenario(
        "perimeter_intrusion",
        "No person may enter the perimeter zone outside business hours.",
        "intrusion",
        ["person"],
    )
    prompt_8 = render_system_prompt("long", scenario, _calibration(8.0))
    prompt_4 = render_system_prompt("long", scenario, _calibration(4.0))
    assert prompt_8 and prompt_4
    assert len(prompt_8) < len(prompt_4)
