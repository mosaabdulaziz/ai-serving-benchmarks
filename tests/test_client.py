import json

import httpx
import pytest

from bench.client import StreamClient, assemble_result, compute_itl, parse_sse_chunk
from bench.types import PreparedPayload, RequestSpec


def _spec(**overrides) -> RequestSpec:
    fields = dict(
        request_id="r-000001",
        shape="A",
        scenario="perimeter_intrusion",
        tier="short",
        seed=1234,
        expected_codes=["107", "233", "391"],
        payload_refs=["f-0"],
        text_blocks=["Analyze the alarm frame and respond in JSON."],
        image_slots=[(0, 768, 432, "frame")],
        max_tokens=160,
        temperature=0.1,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.05,
        reasoning_effort="low",
        schema_key=None,
        stream=True,
        timeout_s=30.0,
    )
    fields.update(overrides)
    return RequestSpec(**fields)


def _payload() -> PreparedPayload:
    return PreparedPayload(
        image_uris=["data:image/jpeg;base64,AAAA"],
        video_uri=None,
        n_images=1,
    )


def _sse_ok_response() -> httpx.Response:
    body = (
        'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":1}}\n\n'
        "data: [DONE]\n\n"
    )
    return httpx.Response(
        200,
        content=body.encode(),
        headers={"content-type": "text/event-stream"},
    )


def _install_mock_send(monkeypatch, handler) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    async def mock_send(self, request, **kwargs):
        requests.append(request)
        outcome = handler(request, len(requests) - 1)
        if isinstance(outcome, Exception):
            raise outcome
        outcome.request = request
        return outcome

    monkeypatch.setattr(httpx.AsyncClient, "send", mock_send)
    return requests


def test_parse_sse_chunk_data_line():
    chunk = parse_sse_chunk('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
    assert chunk["choices"][0]["delta"]["content"] == "hi"


def test_parse_sse_chunk_ignores_comments_and_done():
    assert parse_sse_chunk(": keep-alive") is None
    assert parse_sse_chunk("data: [DONE]") is None
    assert parse_sse_chunk("data: {not valid json") is None
    assert parse_sse_chunk("") is None


def test_assemble_result_ttft_before_ttfc_with_reasoning():
    result = assemble_result(
        spec=_spec(),
        timeline=[(1.0, 0, 12), (1.4, 5, 0)],
        usage={"prompt_tokens": 1500, "completion_tokens": 20},
        finish_reason="stop",
        http_status=200,
        error_class=None,
        t_send=0.0,
        t_end=2.0,
        timeout_s=30.0,
        text="hello",
    )
    assert result.t_first_token - result.t_send == pytest.approx(1.0)
    assert result.t_first_content - result.t_send == pytest.approx(1.4)


def test_assemble_result_role_only_chunk_ignored():
    role_only = assemble_result(
        spec=_spec(),
        timeline=[(0.5, 0, 0)],
        usage=None,
        finish_reason="stop",
        http_status=200,
        error_class=None,
        t_send=0.0,
        t_end=1.0,
        timeout_s=30.0,
        text="",
    )
    assert role_only.t_first_token is None

    role_then_content = assemble_result(
        spec=_spec(),
        timeline=[(0.5, 0, 0), (1.2, 4, 0)],
        usage={"prompt_tokens": 1500, "completion_tokens": 5},
        finish_reason="stop",
        http_status=200,
        error_class=None,
        t_send=0.0,
        t_end=1.8,
        timeout_s=30.0,
        text="done",
    )
    assert role_then_content.t_first_token == pytest.approx(1.2)


def test_compute_itl_normalizes_and_finds_max_stall():
    itl = compute_itl([(0.0, 1, 0), (0.1, 1, 0), (1.0, 1, 0), (1.2, 1, 0)])
    assert itl["max"] == pytest.approx(0.9)
    assert itl["gt_500ms"] == 1
    assert itl["gt_1s"] == 0

    empty = compute_itl([])
    for key in ("p50", "p95", "p99", "max", "gt_500ms", "gt_1s"):
        assert empty[key] == 0


def test_usage_missing_flag():
    result = assemble_result(
        spec=_spec(),
        timeline=[(0.2, 4, 0)],
        usage=None,
        finish_reason="stop",
        http_status=200,
        error_class=None,
        t_send=0.0,
        t_end=0.5,
        timeout_s=30.0,
        text="done",
    )
    assert result.usage is None
    assert result.usage_missing is True


def test_usage_captured_from_final_chunk():
    result = assemble_result(
        spec=_spec(),
        timeline=[(0.2, 4, 0)],
        usage={"prompt_tokens": 1500, "completion_tokens": 42},
        finish_reason="stop",
        http_status=200,
        error_class=None,
        t_send=0.0,
        t_end=0.5,
        timeout_s=30.0,
        text="done",
    )
    assert result.usage == {"prompt_tokens": 1500, "completion_tokens": 42}
    assert result.usage_missing is False


def test_timeout_censored():
    result = assemble_result(
        spec=_spec(),
        timeline=[],
        usage=None,
        finish_reason=None,
        http_status=None,
        error_class="timeout",
        t_send=5.0,
        t_end=45.0,
        timeout_s=30.0,
        text="",
    )
    assert result.censored is True
    assert result.error_class == "timeout"
    assert result.t_end - result.t_send == pytest.approx(30.0)


async def test_error_classes(monkeypatch):
    outcomes = [
        httpx.ConnectError("connection reset"),
        httpx.Response(503, content=b"service unavailable"),
        httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"}),
    ]
    _install_mock_send(monkeypatch, lambda request, index: outcomes[index])

    client = StreamClient("http://mock.test/v1")
    reset = await client.send(_spec(), _payload(), 0.0)
    http_error = await client.send(_spec(), _payload(), 0.0)
    empty = await client.send(_spec(), _payload(), 0.0)
    await client.close()

    assert reset.error_class == "reset"
    assert http_error.error_class == "http"
    assert http_error.http_status == 503
    assert empty.error_class == "empty"


async def test_stream_options_omitted_when_capability_off(monkeypatch):
    requests = _install_mock_send(monkeypatch, lambda request, index: _sse_ok_response())

    off = StreamClient("http://mock.test/v1", stream_usage=False)
    await off.send(_spec(), _payload(), 0.0)
    await off.close()

    on = StreamClient("http://mock.test/v1", stream_usage=True)
    await on.send(_spec(), _payload(), 0.0)
    await on.close()

    assert len(requests) == 2
    body_off = json.loads(requests[0].content)
    body_on = json.loads(requests[1].content)
    assert "stream_options" not in body_off
    assert body_off["stream"] is True
    assert body_on["stream_options"] == {"include_usage": True}


async def test_response_format_omitted_when_schema_none(monkeypatch):
    requests = _install_mock_send(monkeypatch, lambda request, index: _sse_ok_response())
    schema_spec = _spec(schema_key="compact")

    no_schema = StreamClient("http://mock.test/v1")
    await no_schema.send(_spec(schema_key=None), _payload(), 0.0)
    await no_schema.close()

    schema_on = StreamClient("http://mock.test/v1")
    await schema_on.send(schema_spec, _payload(), 0.0)
    await schema_on.close()

    capability_off = StreamClient("http://mock.test/v1", json_schema=False)
    await capability_off.send(schema_spec, _payload(), 0.0)
    await capability_off.close()

    assert len(requests) == 3
    body_no_schema = json.loads(requests[0].content)
    body_with_schema = json.loads(requests[1].content)
    body_capability_off = json.loads(requests[2].content)
    assert "response_format" not in body_no_schema
    assert body_with_schema["response_format"]["type"] == "json_schema"
    assert "response_format" not in body_capability_off
