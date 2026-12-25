"""Procedural frames, seven-segment code plates, mp4 and payload pool."""

import base64
import hashlib
import os
import statistics
import tempfile
import threading
import time
from collections import deque
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bench.profile import ShapeSpec, WorkloadProfile
from bench.types import PreparedPayload, frame_codes_for_request

_SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}

_NOISE_SIGMA = {
    (1280, 720): 7.0,
    (768, 432): 6.5,
    (384, 384): 5.0,
    (1600, 900): 7.0,
}
_DEFAULT_NOISE_SIGMA = 7.0

_JPEG_BYTES_PER_PIXEL = 0.16
_BASE64_FACTOR = 1.37
_JSON_OVERHEAD_PER_IMAGE = 512
_VIDEO_CONTAINER_OVERHEAD = 4096
_PRODUCER_IDLE_S = 5.0


def _fill_value(img: Image.Image, value: int):
    if img.mode == "L":
        return value
    if img.mode == "RGBA":
        return (value, value, value, 255)
    return (value, value, value)


def _draw_digit(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    digit_w: int,
    digit_h: int,
    thickness: int,
    segments: str,
    value,
) -> None:
    t = thickness
    half = t // 2
    x1 = x0 + digit_w - 1
    y1 = y0 + digit_h - 1
    mid_top = y0 + (digit_h - t) // 2
    mid_bottom = mid_top + t - 1

    def rect(ax0: int, ay0: int, ax1: int, ay1: int) -> None:
        if ax1 >= ax0 and ay1 >= ay0:
            draw.rectangle((ax0, ay0, ax1, ay1), fill=value)

    if "a" in segments:
        rect(x0 + half, y0, x1 - half, y0 + t - 1)
    if "g" in segments:
        rect(x0 + half, mid_top, x1 - half, mid_bottom)
    if "d" in segments:
        rect(x0 + half, y1 - t + 1, x1 - half, y1)
    if "f" in segments:
        rect(x0, y0 + half, x0 + t - 1, mid_top - half)
    if "b" in segments:
        rect(x1 - t + 1, y0 + half, x1, mid_top - half)
    if "e" in segments:
        rect(x0, mid_bottom + half, x0 + t - 1, y1 - half)
    if "c" in segments:
        rect(x1 - t + 1, mid_bottom + half, x1, y1 - half)


def draw_code(img: Image.Image, code: str) -> None:
    width, height = img.size
    if not code:
        return
    region_x0 = int(width * 0.75)
    region_y0 = int(height * 0.80)
    margin = max(2, round(height * 0.01))
    plate_x0 = region_x0 + margin
    plate_y0 = region_y0 + margin
    plate_w = max(1, width - region_x0 - 2 * margin)
    plate_h = max(1, height - region_y0 - 2 * margin)
    pad = max(2, round(plate_h * 0.05))
    inner_w = max(1, plate_w - 2 * pad)
    inner_h = max(1, plate_h - 2 * pad)

    n = len(code)
    digit_h = max(4, min(round(height * 0.14), inner_h))
    while True:
        thickness = max(2, round(digit_h * 0.16))
        digit_w = max(thickness * 2, round(digit_h * 0.46))
        gap = round(digit_h * 0.10)
        total_w = n * digit_w + (n - 1) * gap
        if total_w <= inner_w or digit_h <= 4:
            break
        digit_h -= 1
    if total_w > inner_w:
        gap = 0
        thickness = 1
        digit_w = max(1, inner_w // n)
        total_w = n * digit_w

    draw = ImageDraw.Draw(img)
    draw.rectangle((plate_x0, plate_y0, plate_x0 + plate_w - 1, plate_y0 + plate_h - 1), fill=_fill_value(img, 0))
    white = _fill_value(img, 255)
    x = plate_x0 + (plate_w - total_w) // 2
    y = plate_y0 + (plate_h - digit_h) // 2
    for char in code:
        segments = _SEGMENTS.get(char)
        if segments:
            _draw_digit(draw, x, y, digit_w, digit_h, thickness, segments, white)
        x += digit_w + gap


def _random_color(rng: np.random.Generator, low: int, high: int) -> tuple[int, int, int]:
    r, g, b = rng.integers(low, high, size=3)
    return int(r), int(g), int(b)


def _draw_scene_objects(
    draw: ImageDraw.ImageDraw,
    rng: np.random.Generator,
    width: int,
    height: int,
    horizon: int,
) -> None:
    for _ in range(int(rng.integers(2, 5))):
        bw = int(rng.integers(max(8, width // 14), max(16, width // 4)))
        bh = int(rng.integers(max(8, height // 10), max(16, int(horizon * 0.85))))
        bx = int(rng.integers(0, max(1, width - bw)))
        by = horizon - bh + int(rng.integers(-bh // 8, bh // 8 + 1))
        draw.rectangle((bx, by, bx + bw - 1, by + bh - 1), fill=_random_color(rng, 55, 150))
        for _strip in range(int(rng.integers(1, 5))):
            sx0 = bx + max(1, bw // 10)
            sx1 = bx + bw - 1 - max(1, bw // 10)
            sy = by + int(rng.integers(1, max(2, bh - 2)))
            draw.rectangle((sx0, sy, sx1, sy + max(1, bh // 20)), fill=_random_color(rng, 20, 235))

    road_top = horizon + int((height - horizon) * rng.uniform(0.15, 0.35))
    road_tone = int(rng.integers(40, 85))
    draw.rectangle((0, road_top, width - 1, height - 1), fill=(road_tone, road_tone, min(255, road_tone + 8)))
    dash_w = max(2, width // 60)
    dash_h = max(2, height // 90)
    for k in range(int(rng.integers(3, 8))):
        dx = int(min(width - dash_w - 1, k * width / 6 + rng.uniform(0.0, width / 12)))
        dy = int(min(height - dash_h - 1, road_top + (height - road_top) * rng.uniform(0.25, 0.85)))
        draw.rectangle((dx, dy, dx + dash_w, dy + dash_h), fill=_random_color(rng, 170, 245))

    for _ in range(int(rng.integers(1, 3))):
        vw = int(width * rng.uniform(0.10, 0.20))
        vh = max(6, int(vw * rng.uniform(0.35, 0.5)))
        vx = int(rng.integers(0, max(1, width - vw)))
        vy = int(rng.integers(road_top, max(road_top + 1, height - vh + 1)))
        draw.rectangle((vx, vy, vx + vw - 1, vy + vh - 1), fill=_random_color(rng, 40, 200))
        draw.rectangle((vx + vw // 5, vy + vh // 6, vx + vw * 3 // 5, vy + vh // 2), fill=_random_color(rng, 20, 60))
        wheel = max(2, vh // 5)
        draw.ellipse((vx + vw // 8, vy + vh - 2 * wheel, vx + vw // 8 + 2 * wheel, vy + vh - 1), fill=(18, 18, 20))
        draw.ellipse((vx + vw * 5 // 8, vy + vh - 2 * wheel, vx + vw * 5 // 8 + 2 * wheel, vy + vh - 1), fill=(18, 18, 20))

    for _ in range(int(rng.integers(2, 6))):
        ph = int(height * rng.uniform(0.12, 0.26))
        pw = max(4, int(ph * rng.uniform(0.28, 0.38)))
        px = int(rng.integers(0, max(1, width - pw)))
        py = int(rng.integers(horizon, max(horizon + 1, height - ph + 1)))
        draw.ellipse((px, py + ph // 4, px + pw - 1, py + ph - 1), fill=_random_color(rng, 30, 220))
        head_r = max(2, ph // 9)
        cx = px + pw // 2
        draw.ellipse((cx - head_r, py, cx + head_r, py + 2 * head_r), fill=_random_color(rng, 140, 225))


def _render_scene(seed: int, width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    horizon = int(height * rng.uniform(0.36, 0.48))
    sky_top = rng.uniform(35, 110, size=3)
    sky_low = rng.uniform(120, 205, size=3)
    ground_top = rng.uniform(55, 115, size=3)
    ground_low = rng.uniform(25, 75, size=3)

    arr = np.empty((height, width, 3), dtype=np.float32)
    t_sky = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None, None]
    arr[:horizon] = sky_top + (sky_low - sky_top) * t_sky
    t_ground = np.linspace(0.0, 1.0, height - horizon, dtype=np.float32)[:, None, None]
    arr[horizon:] = ground_top + (ground_low - ground_top) * t_ground

    band_offset = np.zeros(height, dtype=np.float32)
    y = 0
    while y < height:
        band_h = int(rng.integers(max(1, height // 12), max(2, height // 4)))
        band_offset[y : y + band_h] = rng.uniform(-28.0, 28.0)
        y += band_h
    arr += band_offset[:, None, None]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    _draw_scene_objects(ImageDraw.Draw(img), rng, width, height, horizon)

    arr = np.asarray(img, dtype=np.float32)
    sigma = _NOISE_SIGMA.get((width, height), _DEFAULT_NOISE_SIGMA)
    noise = rng.standard_normal((height, width), dtype=np.float32) * sigma
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    vignette = 1.0 - 0.16 * (xx * xx + yy * yy)
    arr = (arr + noise[:, :, None]) * vignette[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_frame(seed: int, width: int, height: int, code: str) -> bytes:
    img = _render_scene(seed, width, height)
    draw_code(img, code)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


def make_video(frames_jpeg: list[bytes], fps: float = 2.5) -> bytes:
    if not frames_jpeg:
        raise ValueError("make_video requires at least one frame")
    decoded = [cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR) for frame in frames_jpeg]
    if any(frame is None for frame in decoded):
        raise ValueError("could not decode JPEG frame")
    height, width = decoded[0].shape[:2]
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        try:
            if not writer.isOpened():
                raise RuntimeError("cv2.VideoWriter failed to open mp4v encoder")
            for frame in decoded:
                writer.write(frame)
        finally:
            writer.release()
        with open(path, "rb") as handle:
            return handle.read()
    finally:
        os.unlink(path)


def _estimate_payload_bytes(spec: ShapeSpec, n_requests: int) -> float:
    # Estimated as base64-wrapped q80 frames + data-URI overhead, conservative bytes-per-pixel.
    width, height = spec.resolution
    frame_bytes = width * height * _JPEG_BYTES_PER_PIXEL
    per_payload = spec.n_images * (frame_bytes * _BASE64_FACTOR + _JSON_OVERHEAD_PER_IMAGE) + _VIDEO_CONTAINER_OVERHEAD
    return per_payload * n_requests


class _ShapeState:
    def __init__(self, spec: ShapeSpec, capacity: int):
        self.spec = spec
        self.capacity = capacity
        self.mode: str = "full"
        self.cond = threading.Condition()
        self.prepared: dict[str, PreparedPayload] = {}
        self.pending: deque[str] = deque()
        self.queued: set[str] = set()
        self.thread: threading.Thread | None = None
        self.error: BaseException | None = None


class PayloadPool:
    def __init__(
        self,
        profile: WorkloadProfile,
        seed: int,
        strategy: str = "auto",
        budget_mb: int = 1024,
        max_inflight: int = 16,
    ):
        if strategy not in ("auto", "full", "lookahead"):
            raise ValueError(f"unknown pool strategy: {strategy}")
        self.profile = profile
        self.seed = seed
        self.strategy = strategy
        self.budget_mb = budget_mb
        self.max_inflight = max_inflight
        self._capacity = max(32, 2 * max_inflight)
        self._states: dict[str, _ShapeState] = {}
        self._frame_sizes: list[int] = []
        self._payload_count = 0
        self._resolved_strategy: str | None = None
        self._lock = threading.Lock()

    def _frame_seed(self, shape: str, request_id: str, frame_index: int) -> int:
        key = f"{self.seed}|{shape}|{request_id}|{frame_index}".encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")

    def _codes(self, shape: str, request_id: str, n: int) -> list[str]:
        return frame_codes_for_request(shape, request_id, n)

    def _build_payload(
        self, shape: str, spec: ShapeSpec, request_id: str
    ) -> tuple[PreparedPayload, list[int]]:
        width, height = spec.resolution
        codes = self._codes(shape, request_id, spec.n_images)
        frames = [
            make_frame(self._frame_seed(shape, request_id, index), width, height, code)
            for index, code in enumerate(codes)
        ]
        if spec.visual_path == "video_url":
            video = make_video(frames)
            payload = PreparedPayload(
                image_uris=[],
                video_uri="data:video/mp4;base64," + base64.b64encode(video).decode("ascii"),
                n_images=spec.n_images,
            )
        else:
            payload = PreparedPayload(
                image_uris=["data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii") for frame in frames],
                video_uri=None,
                n_images=spec.n_images,
            )
        return payload, [len(frame) for frame in frames]

    def _record(self, sizes: list[int]) -> None:
        with self._lock:
            self._frame_sizes.extend(sizes)
            self._payload_count += 1

    def _resolve_strategy(self, spec: ShapeSpec, n_requests: int) -> str:
        if self.strategy != "auto":
            return self.strategy
        fits = _estimate_payload_bytes(spec, n_requests) <= self.budget_mb * 1024 * 1024
        return "full" if fits else "lookahead"

    def _produce(self, shape: str, state: _ShapeState) -> None:
        while True:
            with state.cond:
                while state.pending and len(state.prepared) >= state.capacity:
                    state.cond.wait()
                if not state.pending:
                    deadline = time.monotonic() + _PRODUCER_IDLE_S
                    while not state.pending and time.monotonic() < deadline:
                        state.cond.wait(timeout=deadline - time.monotonic())
                    if not state.pending:
                        state.thread = None
                        return
                    continue
                request_id = state.pending.popleft()
                state.queued.discard(request_id)
                state.cond.notify_all()
                if request_id in state.prepared:
                    continue
            try:
                payload, sizes = self._build_payload(shape, state.spec, request_id)
            except Exception as exc:
                with state.cond:
                    state.error = exc
                    state.thread = None
                    state.cond.notify_all()
                return
            with state.cond:
                if request_id not in state.prepared:
                    state.prepared[request_id] = payload
                    self._record(sizes)
                state.cond.notify_all()

    def prepare(self, shape: str, request_ids: list[str]) -> None:
        spec = self.profile.shapes[shape]
        mode = self._resolve_strategy(spec, len(request_ids))
        with self._lock:
            self._resolved_strategy = mode
            state = self._states.get(shape)
            if state is None:
                state = _ShapeState(spec, self._capacity)
                self._states[shape] = state
        with state.cond:
            if state.error is not None:
                raise RuntimeError(f"payload producer failed for shape {shape}") from state.error
            state.mode = mode
            if mode == "full":
                for request_id in request_ids:
                    if request_id in state.prepared or request_id in state.queued:
                        continue
                    payload, sizes = self._build_payload(shape, spec, request_id)
                    state.prepared[request_id] = payload
                    self._record(sizes)
                state.cond.notify_all()
                return
            for request_id in request_ids:
                if request_id in state.prepared or request_id in state.queued:
                    continue
                state.pending.append(request_id)
                state.queued.add(request_id)
            if state.thread is None and state.pending:
                state.thread = threading.Thread(
                    target=self._produce,
                    args=(shape, state),
                    name=f"payload-producer-{shape}",
                    daemon=True,
                )
                state.thread.start()
            state.cond.notify_all()

    def get(self, shape: str, request_id: str) -> PreparedPayload:
        with self._lock:
            state = self._states.get(shape)
        if state is None:
            raise KeyError(f"shape not prepared: {shape}")
        with state.cond:
            while request_id not in state.prepared and state.error is None:
                if state.thread is None and request_id not in state.queued and request_id not in state.pending:
                    raise KeyError(f"payload not prepared: {shape}/{request_id}")
                state.cond.wait()
            if request_id in state.prepared:
                if state.mode == "lookahead":
                    payload = state.prepared.pop(request_id)
                    state.cond.notify_all()
                    return payload
                return state.prepared[request_id]
            raise RuntimeError(f"payload producer failed for shape {shape}") from state.error

    def stats(self) -> dict:
        # min/median/max are over generated per-frame JPEG blobs; count is prepared payloads.
        with self._lock:
            sizes = list(self._frame_sizes)
            count = self._payload_count
            strategy = self._resolved_strategy or self.strategy
        if not sizes:
            return {"strategy": strategy, "count": count, "min_bytes": 0, "median_bytes": 0, "max_bytes": 0}
        return {
            "strategy": strategy,
            "count": count,
            "min_bytes": min(sizes),
            "median_bytes": statistics.median(sizes),
            "max_bytes": max(sizes),
        }
