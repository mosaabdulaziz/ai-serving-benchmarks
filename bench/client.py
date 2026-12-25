"""Async OpenAI-compatible SSE client with per-chunk timing."""

import json
import re
import time

import httpx

from bench.types import PreparedPayload, RequestResult, RequestSpec

_MAX_TEXT_EXCERPT = 4096
_FRAME_RANGE_RE = re.compile(r"frames\s+(\d+)-(\d+)")


def _is_done(line: str) -> bool:
    return line.startswith("data:") and line[5:].strip() == "[DONE]"


def _percentile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def parse_sse_chunk(line: str) -> dict | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return chunk if isinstance(chunk, dict) else None


def compute_itl(
    timeline: list[tuple[float, int, int]],
    completion_tokens: int | None = None,
) -> dict:
    token_entries = [entry for entry in timeline if entry[1] + entry[2] > 0]
    total_chars = sum(entry[1] + entry[2] for entry in token_entries)
    gaps: list[float] = []
    normalized: list[float] = []
    for previous, current in zip(token_entries, token_entries[1:]):
        gap = current[0] - previous[0]
        gaps.append(gap)
        if completion_tokens is not None and completion_tokens > 0 and total_chars > 0:
            est_tokens = max(
                1.0,
                completion_tokens * (current[1] + current[2]) / total_chars,
            )
            normalized.append(gap / est_tokens)
        else:
            normalized.append(gap)
    if not gaps:
        return {
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "gt_500ms": 0,
            "gt_1s": 0,
        }
    ordered = sorted(normalized)
    return {
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": max(gaps),
        "gt_500ms": sum(1 for gap in gaps if gap > 0.5),
        "gt_1s": sum(1 for gap in gaps if gap > 1.0),
    }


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
    token_entries = [entry for entry in timeline if entry[1] + entry[2] > 0]
    first_content = next((t for t, content, _ in timeline if content > 0), None)
    censored = error_class == "timeout"
    if censored:
        t_end = min(t_end, t_send + timeout_s)
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return RequestResult(
        request_id=spec.request_id,
        shape=spec.shape,
        scenario=spec.scenario,
        tier=spec.tier,
        t_sched=t_send,
        t_send=t_send,
        t_first_token=token_entries[0][0] if token_entries else None,
        t_first_content=first_content,
        t_last_token=token_entries[-1][0] if token_entries else None,
        t_end=t_end,
        usage=usage,
        usage_missing=usage is None,
        finish_reason=finish_reason,
        http_status=http_status,
        error_class=error_class,
        text_excerpt=text[:_MAX_TEXT_EXCERPT],
        itl=compute_itl(timeline, completion_tokens=completion_tokens),
        n_images=len(spec.image_slots),
        prep_ms=0.0,
        censored=censored,
    )


def _interleave_headers_and_images(
    headers: list[str], image_uris: list[str]
) -> list[dict]:
    content: list[dict] = []
    parsed_ranges = [_FRAME_RANGE_RE.search(header) for header in headers]
    if all(match is not None for match in parsed_ranges):
        for header, match in zip(headers, parsed_ranges):
            assert match is not None
            start = int(match.group(1))
            end = int(match.group(2))
            content.append({"type": "text", "text": header})
            for uri in image_uris[start : end + 1]:
                content.append({"type": "image_url", "image_url": {"url": uri}})
        return content

    n_headers = len(headers)
    n_images = len(image_uris)
    base, extra = divmod(n_images, n_headers)
    cursor = 0
    for index, header in enumerate(headers):
        count = base + (1 if index < extra else 0)
        content.append({"type": "text", "text": header})
        for uri in image_uris[cursor : cursor + count]:
            content.append({"type": "image_url", "image_url": {"url": uri}})
        cursor += count
    return content


def _build_messages(
    spec: RequestSpec, payload: PreparedPayload
) -> list[dict]:
    messages: list[dict] = []
    if len(spec.text_blocks) > 1:
        messages.append({"role": "system", "content": spec.text_blocks[0]})
        user_blocks = spec.text_blocks[1:]
    else:
        user_blocks = spec.text_blocks
    if len(user_blocks) > 1 and payload.video_uri is None and payload.image_uris:
        content = _interleave_headers_and_images(user_blocks[:-1], payload.image_uris)
        content.append({"type": "text", "text": user_blocks[-1]})
    else:
        content = [{"type": "text", "text": block} for block in user_blocks]
        if payload.video_uri is not None:
            content.append({"type": "video_url", "video_url": {"url": payload.video_uri}})
        else:
            content.extend(
                {"type": "image_url", "image_url": {"url": uri}}
                for uri in payload.image_uris
            )
    messages.append({"role": "user", "content": content})
    return messages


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
        extra_body: bool = True,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.stream_usage = stream_usage
        self.json_schema = json_schema
        self.timeout_s = timeout_s
        self.model = model
        self.schemas = schemas
        self.extra_body = extra_body
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._http = httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def _response_format(self, spec: RequestSpec) -> dict | None:
        if spec.schema_key is None or not self.json_schema:
            return None
        schema_def = (self.schemas or {}).get(spec.schema_key, {})
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_def.get("name", spec.schema_key),
                "strict": schema_def.get("strict", True),
                "schema": schema_def.get("schema", {"type": "object"}),
            },
        }

    def _build_body(self, spec: RequestSpec, payload: PreparedPayload) -> dict:
        body = {
            "model": self.model,
            "messages": _build_messages(spec, payload),
            "stream": spec.stream,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "top_p": spec.top_p,
        }
        if self.extra_body:
            if spec.top_k is not None:
                body["top_k"] = spec.top_k
            if spec.repetition_penalty is not None:
                body["repetition_penalty"] = spec.repetition_penalty
            if spec.reasoning_effort is not None:
                body["reasoning_effort"] = spec.reasoning_effort
        if spec.stream and self.stream_usage:
            body["stream_options"] = {"include_usage": True}
        response_format = self._response_format(spec)
        if response_format is not None:
            body["response_format"] = response_format
        return body

    async def _consume_stream(
        self,
        response: httpx.Response,
        timeline: list[tuple[float, int, int]],
        text_parts: list[str],
    ) -> tuple[dict | None, str | None]:
        usage: dict | None = None
        finish_reason: str | None = None
        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line:
                continue
            if _is_done(line):
                break
            chunk = parse_sse_chunk(line)
            if chunk is None:
                continue
            chunk_usage = chunk.get("usage")
            if chunk_usage is not None:
                usage = chunk_usage
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or ""
            if content or reasoning:
                timeline.append((time.monotonic(), len(content), len(reasoning)))
                if content:
                    text_parts.append(content)
            chunk_finish = choice.get("finish_reason")
            if chunk_finish is not None:
                finish_reason = chunk_finish
        return usage, finish_reason

    async def send(
        self, spec: RequestSpec, payload: PreparedPayload, t_sched: float
    ) -> RequestResult:
        request_timeout = spec.timeout_s if spec.timeout_s > 0 else self.timeout_s
        timeline: list[tuple[float, int, int]] = []
        text_parts: list[str] = []
        usage: dict | None = None
        finish_reason: str | None = None
        http_status: int | None = None
        error_class: str | None = None
        t_send = time.monotonic()
        t_end = t_send
        try:
            if spec.stream:
                async with self._http.stream(
                    "POST",
                    self._endpoint,
                    json=self._build_body(spec, payload),
                    timeout=request_timeout,
                ) as response:
                    http_status = response.status_code
                    if response.status_code == 200:
                        usage, finish_reason = await self._consume_stream(
                            response, timeline, text_parts
                        )
                        if not timeline:
                            error_class = "empty"
                    else:
                        error_class = "http"
                    t_end = time.monotonic()
            else:
                response = await self._http.post(
                    self._endpoint,
                    json=self._build_body(spec, payload),
                    timeout=request_timeout,
                )
                http_status = response.status_code
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except json.JSONDecodeError:
                        error_class = "parse"
                    else:
                        if not isinstance(data, dict):
                            error_class = "parse"
                        else:
                            raw_usage = data.get("usage")
                            if isinstance(raw_usage, dict):
                                usage = raw_usage
                            choices = data.get("choices") or []
                            if choices:
                                choice = choices[0]
                                finish_reason = choice.get("finish_reason")
                                message = choice.get("message") or {}
                                content = message.get("content") or ""
                                if content:
                                    text_parts.append(content)
                            if not text_parts:
                                error_class = "empty"
                else:
                    error_class = "http"
                t_end = time.monotonic()
        except httpx.TimeoutException:
            error_class = "timeout"
            t_end = time.monotonic()
        except httpx.HTTPError:
            error_class = "reset"
            t_end = time.monotonic()

        result = assemble_result(
            spec=spec,
            timeline=timeline,
            usage=usage,
            finish_reason=finish_reason,
            http_status=http_status,
            error_class=error_class,
            t_send=t_send,
            t_end=t_end,
            timeout_s=request_timeout,
            text="".join(text_parts),
        )
        result.t_sched = t_sched
        result.prep_ms = 0.0
        return result

    async def close(self) -> None:
        await self._http.aclose()
