import json
import threading
import time
from contextlib import contextmanager

import httpx
import pytest

from bench.adapters import parse_metrics
from bench.mock_server import MockScript, create_server


@contextmanager
def _running_mock(recipes, metrics_adapter=None):
    server = create_server(
        port=0,
        script=MockScript(recipes=list(recipes)),
        metrics_adapter=metrics_adapter,
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        port = server.server_address[1]
        yield server, f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _chat_body(content):
    return {
        "model": "mock",
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": content}],
    }


def _prompt_with_codes(codes):
    return f"Analyze the frames and report frame_codes. __codes:{','.join(codes)}__"


def _post_chat(base_url, content, timeout=5.0):
    return httpx.post(
        f"{base_url}/v1/chat/completions",
        json=_chat_body(content),
        timeout=timeout,
    )


def _parse_sse(text):
    events = []
    done = False
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            done = True
            continue
        events.append(json.loads(payload))
    return events, done


def _deltas(events):
    deltas = []
    for event in events:
        for choice in event.get("choices") or []:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                deltas.append(delta)
    return deltas


def _content(events):
    return "".join(delta.get("content") or "" for delta in _deltas(events))


def _has_content_delta(event):
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content"):
            return True
    return False


def _finish_reasons(events):
    return {
        choice.get("finish_reason")
        for event in events
        for choice in (event.get("choices") or [])
        if choice.get("finish_reason")
    }


def _usages(events):
    return [event["usage"] for event in events if event.get("usage")]


def _is_invalid_json(payload):
    try:
        json.loads(payload)
    except json.JSONDecodeError:
        return True
    return False


def test_mock_streams_sse_with_usage():
    recipe = {
        "kind": "stream",
        "tokens": [
            {"reasoning_content": "checking the frame"},
            {"content": '{"frame_codes": ["107"]}'},
        ],
        "delay_ms": 100,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 400, "completion_tokens": 12},
        "include_usage": True,
    }
    with _running_mock([recipe]) as (server, base_url):
        started = time.perf_counter()
        first_content_at = None
        events = []
        done = False
        with httpx.Client(timeout=10.0) as client:
            with client.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json=_chat_body("Read the frame."),
            ) as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        done = True
                        continue
                    event = json.loads(payload)
                    events.append(event)
                    if first_content_at is None and _has_content_delta(event):
                        first_content_at = time.perf_counter()
        assert done
        assert first_content_at is not None
        assert first_content_at - started >= 0.05
        assert _content(events) == '{"frame_codes": ["107"]}'
        assert any(
            delta.get("reasoning_content") == "checking the frame"
            for delta in _deltas(events)
        )
        assert "stop" in _finish_reasons(events)
        assert any(
            usage.get("prompt_tokens") == 400 and usage.get("completion_tokens") == 12
            for usage in _usages(events)
        )
        assert server.requests[0]["stream"] is True


def test_mock_scripts_invalid_json_and_frame_variants():
    expected_codes = ["107", "233", "391"]
    prompt = _prompt_with_codes(expected_codes)
    usage = {"prompt_tokens": 400, "completion_tokens": 12}

    invalid_recipe = {"kind": "invalid_json", "finish_reason": "stop"}
    with _running_mock([invalid_recipe]) as (_server, base_url):
        response = _post_chat(base_url, prompt)
    assert response.status_code == 200
    events, done = _parse_sse(response.text)
    assert done
    text = _content(events)
    assert text.strip()
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)
    assert "stop" in _finish_reasons(events)

    for mode in ("exact", "drop", "swap", "foreign", "missing"):
        recipe = {
            "kind": "frame_codes",
            "echo": mode,
            "usage": usage,
            "include_usage": True,
            "finish_reason": "stop",
        }
        with _running_mock([recipe]) as (_server, base_url):
            response = _post_chat(base_url, prompt)
        assert response.status_code == 200, mode
        events, done = _parse_sse(response.text)
        assert done, mode
        assert "stop" in _finish_reasons(events), mode
        assert any(item.get("prompt_tokens") == 400 for item in _usages(events)), mode
        parsed = json.loads(_content(events))
        assert isinstance(parsed, dict), mode
        if mode == "missing":
            assert "frame_codes" not in parsed
            continue
        codes = parsed["frame_codes"]
        assert isinstance(codes, list), mode
        if mode == "exact":
            assert codes == expected_codes
        elif mode == "drop":
            assert len(codes) < len(expected_codes)
            assert codes == [code for code in expected_codes if code in codes]
        elif mode == "swap":
            assert sorted(codes) == sorted(expected_codes)
            assert codes != expected_codes
        elif mode == "foreign":
            assert any(code not in expected_codes for code in codes)

    with _running_mock([{"kind": "frame_codes", "echo": "exact"}]) as (
        _server,
        base_url,
    ):
        response = _post_chat(base_url, "Analyze the frames.")
    assert response.status_code == 200
    events, done = _parse_sse(response.text)
    assert done
    assert isinstance(json.loads(_content(events)), dict)

    with _running_mock([{"kind": "http_503"}]) as (_server, base_url):
        response = _post_chat(base_url, prompt)
    assert response.status_code == 503

    with _running_mock([{"kind": "timeout", "delay_ms": 1000}]) as (_server, base_url):
        with pytest.raises(httpx.TimeoutException):
            _post_chat(base_url, prompt, timeout=0.2)

    with _running_mock([{"kind": "empty"}]) as (_server, base_url):
        response = _post_chat(base_url, prompt)
    assert response.status_code == 200
    events, done = _parse_sse(response.text)
    assert done
    assert _content(events) == ""

    no_usage_recipe = {
        "kind": "no_usage",
        "tokens": [{"content": "hello"}],
        "delay_ms": 0,
        "finish_reason": "stop",
    }
    with _running_mock([no_usage_recipe]) as (_server, base_url):
        response = _post_chat(base_url, prompt)
    assert response.status_code == 200
    events, done = _parse_sse(response.text)
    assert done
    assert _content(events).strip()
    assert _usages(events) == []

    malformed_recipe = {
        "kind": "malformed_chunk",
        "tokens": [{"content": "hello"}],
        "delay_ms": 0,
        "finish_reason": "stop",
    }
    with _running_mock([malformed_recipe]) as (_server, base_url):
        response = _post_chat(base_url, prompt)
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.strip()]
    assert any(line.startswith(":") for line in lines)
    payloads = [
        line[len("data:") :].strip() for line in lines if line.startswith("data:")
    ]
    assert "[DONE]" in payloads
    assert any(
        payload and payload != "[DONE]" and _is_invalid_json(payload)
        for payload in payloads
    )
    valid_events = [
        json.loads(payload)
        for payload in payloads
        if payload and payload != "[DONE]" and not _is_invalid_json(payload)
    ]
    assert any(_has_content_delta(event) for event in valid_events)


def test_mock_health_endpoint():
    with _running_mock([]) as (_server, base_url):
        response = httpx.get(f"{base_url}/health", timeout=5.0)
    assert response.status_code == 200


def test_mock_metrics_endpoint():
    with _running_mock([], metrics_adapter="vllm") as (_server, base_url):
        response = httpx.get(f"{base_url}/metrics", timeout=5.0)
    assert response.status_code == 200
    metrics = parse_metrics("vllm", response.text)
    assert {
        "num_requests_running",
        "num_requests_waiting",
        "gpu_cache_usage",
        "preemptions_total",
        "prefix_cache_hit_rate",
    } <= set(metrics)
