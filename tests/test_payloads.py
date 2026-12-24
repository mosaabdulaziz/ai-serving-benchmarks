from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bench.payloads import PayloadPool, make_frame, make_video
from bench.profile import PromptTier, ShapeSpec, WorkloadProfile


def minimal_profile() -> WorkloadProfile:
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
        "C-video": ShapeSpec(
            name="C-video",
            n_images=10,
            resolution=(1280, 720),
            visual_path="video_url",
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
        "short": PromptTier(name="short", target_tokens=400),
        "medium": PromptTier(name="medium", target_tokens=1400),
        "long": PromptTier(name="long", target_tokens=4000),
    }
    return WorkloadProfile(
        path=Path("minimal_profile.yaml"),
        shapes=shapes,
        tiers=tiers,
        scenarios={},
        schemas={},
        weights={"A": 0.70, "C-video": 0.15, "C-images": 0.15},
        thresholds={},
        sampling={},
        schedules={},
        seeds={},
    )


def test_frame_dimensions_and_jpeg_format():
    data = make_frame(1, 1280, 720, "107")
    with Image.open(BytesIO(data)) as img:
        assert img.size == (1280, 720)
        assert img.format == "JPEG"


def test_frames_unique_for_distinct_seeds():
    assert make_frame(1, 768, 432, "107") != make_frame(2, 768, 432, "107")


def test_code_plate_is_high_contrast():
    data = make_frame(3, 768, 432, "888")
    with Image.open(BytesIO(data)) as img:
        gray = np.asarray(img.convert("L"))
    height, width = gray.shape
    plate = gray[int(height * 0.80) :, int(width * 0.75) :]
    assert plate.size > 0
    assert (plate < 30).any()
    assert (plate > 220).any()


def test_video_ten_frames_at_2_5_fps(tmp_path):
    frames = [make_frame(i, 1280, 720, f"{100 + i}") for i in range(10)]
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(make_video(frames))
    cap = cv2.VideoCapture(str(video_path))
    try:
        assert cap.isOpened()
        assert abs(cap.get(cv2.CAP_PROP_FPS) - 2.5) <= 0.2
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        assert (width, height) == (1280, 720)
        count = 0
        while True:
            ok, _frame = cap.read()
            if not ok:
                break
            count += 1
        assert count == 10
    finally:
        cap.release()


def test_pool_full_strategy_stats_in_band():
    pool = PayloadPool(minimal_profile(), seed=1234, strategy="full", budget_mb=64)
    pool.prepare("C-images", ["r-1", "r-2", "r-3"])
    stats = pool.stats()
    assert stats["strategy"] == "full"
    assert stats["count"] == 3
    assert 40_000 <= stats["median_bytes"] <= 400_000


def test_pool_returns_prepared_payload_with_correct_uris():
    profile = minimal_profile()
    image_pool = PayloadPool(profile, seed=99, strategy="full")
    image_pool.prepare("A", ["r-1"])
    image_payload = image_pool.get("A", "r-1")
    assert len(image_payload.image_uris) == 1
    assert image_payload.image_uris[0].startswith("data:image/jpeg;base64,")

    video_pool = PayloadPool(profile, seed=99, strategy="full")
    video_pool.prepare("C-video", ["r-1"])
    video_payload = video_pool.get("C-video", "r-1")
    assert video_payload.video_uri is not None
    assert video_payload.video_uri.startswith("data:video/mp4;base64,")


def test_lookahead_pool_blocks_until_ready():
    pool = PayloadPool(minimal_profile(), seed=7, strategy="lookahead")
    pool.prepare("C-images", ["r-1"])
    payload = pool.get("C-images", "r-1")
    assert payload.n_images == 10


def test_pool_budget_forces_lookahead():
    pool = PayloadPool(minimal_profile(), seed=1234, strategy="auto", budget_mb=1)
    pool.prepare("C-images", ["r-1", "r-2", "r-3"])
    assert pool.stats()["strategy"] == "lookahead"
