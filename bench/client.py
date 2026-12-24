"""Async OpenAI-compatible SSE client with per-chunk timing."""

from bench.types import PreparedPayload, RequestResult, RequestSpec


def parse_sse_chunk(line: str) -> dict | None:
    raise NotImplementedError


def compute_itl(timeline: list[tuple[float, int, int]]) -> dict:
    raise NotImplementedError


def assemble_result(
    *,
    spec: RequestSpec,
    timeline: list[tuple[float, int, int]],
    usage: dict | None,
    finish_reason: str | None,
    http_status: int | None,
    error_class: str | None,
    t_send: float,
    t_end: float,
    timeout_s: float,
    text: str,
) -> RequestResult:
    raise NotImplementedError


class StreamClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        stream_usage: bool = True,
        json_schema: bool = True,
        timeout_s: float = 30.0,
        model: str = "default",
        schemas: dict | None = None,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.stream_usage = stream_usage
        self.json_schema = json_schema
        self.timeout_s = timeout_s
        self.model = model
        self.schemas = schemas

    async def send(
        self, spec: RequestSpec, payload: PreparedPayload, t_sched: float
    ) -> RequestResult:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError
