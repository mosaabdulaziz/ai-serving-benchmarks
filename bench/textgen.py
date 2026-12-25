"""Synthetic surveillance prompt corpus and length calibration."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from bench.profile import PromptTier


@dataclass(frozen=True)
class Calibration:
    model_slug: str
    tokens_per_filler_sentence: float
    measured: dict[str, int]
    created_utc: str


FILLER_SENTENCES: list[str] = [
    "The camera monitors the main entrance and the adjacent pedestrian walkway.",
    "All detections refer to objects visible within the current camera field of view.",
    "Zone rules describe where people, vehicles, and objects are allowed to be.",
    "An alert should be judged against the zone rule stated in the request.",
    "Frames are sampled in chronological order from the same camera feed.",
    "Each sampled frame may carry a three-digit code on a high-contrast plate.",
    "Report frame codes in the order the frames appear, without reordering them.",
    "If a frame code is not legible, leave it out instead of guessing the digits.",
    "People are usually detected as upright figures with a head and torso outline.",
    "Vehicles include cars, vans, trucks, and other wheeled road traffic.",
    "A parked vehicle can be normal in a parking bay and unusual in a fire lane.",
    "Short visits near an entrance are common and rarely require escalation.",
    "Repeated back-and-forth movement near a doorway can indicate loitering.",
    "A person following another person closely through a gate may be tailgating.",
    "Crowded areas produce overlapping detections and partial occlusions.",
    "Low-light scenes often contain sensor noise that should not be called an object.",
    "Shadows, foliage, and small animals can trigger false alarms.",
    "Weather effects such as rain or glare may reduce image clarity.",
    "A detection label is a hint and should be checked against the visible scene.",
    "Count only objects that are actually visible in the supplied frames.",
    "Do not identify individuals or infer personal attributes from appearance.",
    "Describe clothing or object colors only when they help distinguish a subject.",
    "Mention the camera position when it affects what can be seen.",
    "State clearly when an observation is blocked or only partially visible.",
    "Uncertain evidence should be reported as uncertain rather than forced into a verdict.",
    "The alert type summarizes why the monitoring system raised the event.",
    "An intrusion alert requires evidence of entry into a restricted area.",
    "A loitering alert requires evidence of prolonged presence in one place.",
    "A tailgating alert requires evidence of two people passing through one access point.",
    "A restricted-zone vehicle alert requires a vehicle inside a marked prohibited area.",
    "A false-alarm review should explain which benign object likely caused the trigger.",
    "Time stamps help order events when several cameras report the same incident.",
    "The operator question tells you what the downstream workflow needs to know.",
    "Answer the operator question directly in the requested output format.",
    "Keep descriptions factual and avoid speculation about intent.",
    "Avoid repeating the same phrase many times in a single response.",
    "Use plain punctuation and standard capitalization in text responses.",
    "JSON responses must be valid objects with no trailing commas or comments.",
    "Do not wrap JSON responses in markdown fences or add explanatory prose.",
    "Use only the field names and value types defined by the requested schema.",
    "Numbers in JSON fields should be written as numbers, not quoted strings.",
    "Boolean fields should use true or false rather than yes or no.",
    "Empty lists are appropriate when no qualifying item was observed.",
    "Confidence values express how strongly the visible evidence supports a decision.",
    "Evidence entries should reference concrete visual observations from the frames.",
    "A brief summary is easier for an operator to scan than a long narrative.",
    "When two interpretations are equally plausible, report the ambiguity.",
    "Consistent wording across requests keeps audit logs easy to compare.",
]

INSTRUCTION_BANK: dict[str, list[str]] = {
    "short": [
        "You are a security-camera alarm triage assistant.",
        "Review the attached frame and any detection labels supplied with the alarm.",
        "Decide whether the described activity violates the stated zone rule.",
        "Reply with one compact JSON object and no surrounding prose.",
        "Include the three-digit frame codes visible in the image, in order.",
    ],
    "medium": [
        "You are a security-camera alarm triage assistant for a monitored site.",
        "Review each alarm against the zone rule, alert type, and listed detections.",
        "Describe only what is visible in the supplied frames; do not speculate about identity.",
        "Treat partial or ambiguous evidence as an uncertain observation and say so in the verdict.",
        "Reply with one JSON object that matches the requested schema exactly, without markdown fences or prose.",
        "Read every three-digit frame code in the frames and return them in chronological order.",
        "If no code is legible, return an empty frame_codes list rather than inventing digits.",
    ],
    "long": [
        "You are a site-monitoring analyst reviewing multi-frame camera evidence.",
        "You receive a sequence of frames from one camera together with zone rules and alarm context.",
        "Build a chronological account of visible people, vehicles, and objects across the sequence.",
        "Compare the observed activity with the zone rule and note the exact point where it changes.",
        "Distinguish confirmed observations from inferences and state uncertainty plainly.",
        "Report frame codes for each sampled frame in chronological order, preserving leading zeros.",
        "Return one JSON object matching the incident schema with no markdown fences or extra prose.",
        "Keep descriptions factual, concise, and limited to what the frames show.",
    ],
    "alert": [
        "You are a security-camera alert description assistant.",
        "Write a short plain-text description of the alarm for an operator queue.",
        "State the camera, the observed activity, and why the alert was raised.",
        "Mention visible frame codes when they are legible and omit them when they are not.",
        "Do not use markdown, bullet lists, or JSON; return one or two direct sentences.",
    ],
    "default": [
        "You are a security-camera alarm triage assistant.",
        "Review the supplied alarm context and camera evidence carefully.",
        "Follow the requested output format exactly and report only visible evidence.",
    ],
}

_TIER_TARGET_TOKENS: dict[str, int] = {
    "short": 400,
    "medium": 1400,
    "long": 4000,
    "alert": 900,
}
_DEFAULT_TARGET_TOKENS = 1400


def _instruction_block(tier_name: str) -> str:
    lines = INSTRUCTION_BANK.get(tier_name, INSTRUCTION_BANK["default"])
    return "\n".join(lines)


def _filler_block(n_sentences: int) -> str:
    if n_sentences <= 0:
        return ""
    return " ".join(
        FILLER_SENTENCES[index % len(FILLER_SENTENCES)]
        for index in range(n_sentences)
    )


def _heuristic_filler_count(target_tokens: int) -> int:
    target_chars = heuristic_scale(target_tokens)
    average_chars = sum(len(sentence) for sentence in FILLER_SENTENCES) / len(
        FILLER_SENTENCES
    )
    return math.ceil(target_chars / average_chars)


def _build_prefix(tier_name: str, n_filler: int) -> str:
    instructions = _instruction_block(tier_name)
    filler = _filler_block(n_filler)
    if not filler:
        return instructions
    return f"{instructions}\n\n{filler}"


def static_prefix(tier_name: str, tier: PromptTier) -> str:
    return _build_prefix(tier_name, _heuristic_filler_count(tier.target_tokens))


def static_prefix_calibrated(
    tier_name: str, tier: PromptTier, calibration: Calibration | None
) -> str:
    if calibration is None or calibration.tokens_per_filler_sentence <= 0:
        return static_prefix(tier_name, tier)
    n_filler = math.ceil(tier.target_tokens / calibration.tokens_per_filler_sentence)
    return _build_prefix(tier_name, n_filler)


def dynamic_suffix(scenario: dict, camera: str, clock: str) -> str:
    detections = ", ".join(str(item) for item in scenario["detections"])
    lines = [
        f"Camera: {camera}",
        f"Timestamp: {clock}",
        f"Alert type: {scenario['alert_type']}",
        f"Zone rule: {scenario['zone_rule']}",
        f"Detections: {detections or 'none reported'}",
    ]
    question = scenario.get("chat_question")
    if question:
        lines.append(f"Operator question: {question}")
    return "\n".join(lines)


def render_system_prompt(
    tier_name: str, scenario: dict, calibration: Calibration | None
) -> str:
    target_tokens = _TIER_TARGET_TOKENS.get(tier_name, _DEFAULT_TARGET_TOKENS)
    if calibration is None:
        tier = PromptTier(name=tier_name, target_tokens=target_tokens)
        prefix = static_prefix(tier_name, tier)
    else:
        n_filler = math.ceil(target_tokens / calibration.tokens_per_filler_sentence)
        prefix = _build_prefix(tier_name, n_filler)
    camera = f"cam-{scenario.get('key', 'unknown')}"
    clock = "2026-01-01T00:00:00Z"
    return f"{prefix}\n\n{dynamic_suffix(scenario, camera, clock)}"


def heuristic_scale(target_tokens: int) -> int:
    return math.ceil(target_tokens * 4)


def load_calibration(path: Path) -> Calibration | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Calibration(
        model_slug=str(data["model_slug"]),
        tokens_per_filler_sentence=float(data["tokens_per_filler_sentence"]),
        measured={str(key): int(value) for key, value in data["measured"].items()},
        created_utc=str(data["created_utc"]),
    )


def save_calibration(path: Path, cal: Calibration) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_slug": cal.model_slug,
        "tokens_per_filler_sentence": cal.tokens_per_filler_sentence,
        "measured": cal.measured,
        "created_utc": cal.created_utc,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
