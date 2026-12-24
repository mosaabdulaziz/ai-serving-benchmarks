"""Procedural frames, seven-segment code plates, mp4 and payload pool."""

from PIL import Image

from bench.profile import WorkloadProfile
from bench.types import PreparedPayload


def make_frame(seed: int, width: int, height: int, code: str) -> bytes:
    raise NotImplementedError


def draw_code(img: Image.Image, code: str) -> None:
    raise NotImplementedError


def make_video(frames_jpeg: list[bytes], fps: float = 2.5) -> bytes:
    raise NotImplementedError


class PayloadPool:
    def __init__(
        self,
        profile: WorkloadProfile,
        seed: int,
        strategy: str = "auto",
        budget_mb: int = 1024,
        max_inflight: int = 16,
    ):
        self.profile = profile
        self.seed = seed
        self.strategy = strategy
        self.budget_mb = budget_mb
        self.max_inflight = max_inflight

    def prepare(self, shape: str, request_ids: list[str]) -> None:
        raise NotImplementedError

    def get(self, shape: str, request_id: str) -> PreparedPayload:
        raise NotImplementedError

    def stats(self) -> dict:
        raise NotImplementedError
