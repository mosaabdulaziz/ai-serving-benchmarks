"""Stdlib mock OpenAI-compatible SSE server for local development and tests."""

import json
import re
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_CODES_RE = re.compile(r"__codes:([0-9]+(?:,[0-9]+)*)__")
_DEFAULT_CODES = ["107", "233", "391"]
_INVALID_JSON_TEXT = 'Sure, here is my reading of the frames: {"frame_codes": ["107"'
_TRUNCATED_DELTA = '{"choices": [{"index": 0, "delta": {"conten'
_DONE_LINE = "data: [DONE]\n\n"


@dataclass
class MockScript:
    recipes: list[dict]


def _extract_prompt_text(body: dict) -> str:
    parts: list[str] = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    return "\n".join(parts)


def _response_schema(body: dict) -> dict | None:
    fmt = body.get("response_format")
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        return None
    inner = fmt.get("json_schema")
    if not isinstance(inner, dict):
        return None
    schema = inner.get("schema")
    return schema if isinstance(schema, dict) else None


def _select_recipe(script: MockScript, text: str, index: int) -> dict:
    recipes = script.recipes
    if not recipes:
        return {"kind": "empty"}
    for recipe in recipes:
        hint = recipe.get("hint")
        if hint and hint in text:
            return recipe
    return recipes[index % len(recipes)]


def _foreign_code(codes: list[str]) -> str:
    return next(f"{i:03d}" for i in range(1000) if f"{i:03d}" not in codes)


def _property_value(name: str, subschema: object) -> object:
    if not isinstance(subschema, dict):
        return None
    enum = subschema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = subschema.get("type")
    if kind == "string":
        return "no_person" if name == "verdict" else "ok"
    if kind == "integer":
        return 0
    if kind == "number":
        return 0.0
    if kind == "boolean":
        return False
    if kind == "null":
        return None
    if kind == "array":
        items = subschema.get("items")
        if isinstance(items, dict) and items.get("type") == "string":
            return ["visible subject"]
        return []
    if kind == "object":
        return {}
    return None


def _schema_fill(schema: dict) -> dict:
    properties = schema.get("properties")
    required = schema.get("required")
    if not isinstance(properties, dict) or not isinstance(required, list):
        return {}
    payload: dict = {}
    for key in required:
        if isinstance(key, str) and key != "frame_codes" and key in properties:
            payload[key] = _property_value(key, properties[key])
    return payload


def _frame_codes_payload(text: str, mode: str, schema: dict | None = None) -> dict:
    match = _CODES_RE.search(text)
    codes = match.group(1).split(",") if match else list(_DEFAULT_CODES)
    if mode == "exact":
        frame_codes: list[str] | None = codes
    elif mode == "drop":
        frame_codes = codes[:-1]
    elif mode == "swap":
        frame_codes = list(reversed(codes))
    elif mode == "foreign":
        frame_codes = codes + [_foreign_code(codes)]
    elif mode == "missing":
        frame_codes = None
    else:
        raise ValueError(f"unknown frame_codes echo mode: {mode}")
    if schema is None:
        if frame_codes is None:
            return {"verdict": "no_person"}
        return {"frame_codes": frame_codes}
    payload = _schema_fill(schema)
    properties = schema.get("properties")
    if (
        frame_codes is not None
        and isinstance(properties, dict)
        and "frame_codes" in properties
    ):
        payload["frame_codes"] = frame_codes
    return payload


def _chunk(model: str, delta: dict, finish_reason: str | None = None) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _usage_chunk(model: str, usage: dict) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [],
        "usage": usage,
    }


def _metrics_text(adapter: str) -> str | None:
    if adapter == "vllm":
        return (
            "vllm:num_requests_running 1\n"
            "vllm:num_requests_waiting 0\n"
            "vllm:gpu_cache_usage_perc 0.42\n"
            "vllm:num_preemptions_total 0\n"
            "vllm:prefix_cache_queries_total 100\n"
            "vllm:prefix_cache_hits_total 25\n"
        )
    if adapter == "sglang":
        return (
            "sglang:num_running_reqs 1\n"
            "sglang:num_waiting_reqs 0\n"
            "sglang:token_usage 0.42\n"
            "sglang:num_preemptions_total 0\n"
            "sglang:cache_hit_rate 0.25\n"
        )
    return None


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args) -> None:
        pass

    def do_GET(self) -> None:
        try:
            self._route_get()
        except OSError:
            self.close_connection = True

    def do_POST(self) -> None:
        try:
            self._route_post()
        except OSError:
            self.close_connection = True

    def _route_get(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/metrics":
            self._route_metrics()
        else:
            self._send_json(404, {"error": "not found"})

    def _route_metrics(self) -> None:
        adapter = self.server.metrics_adapter
        text = _metrics_text(adapter) if adapter else None
        if text is None:
            self._send_json(404, {"error": "metrics unavailable"})
            return
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _route_post(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "invalid JSON body"})
            return
        with self.server.requests_lock:
            index = len(self.server.requests)
            self.server.requests.append(body)
        text = _extract_prompt_text(body)
        recipe = _select_recipe(self.server.script, text, index)
        schema = _response_schema(body)
        stream = bool(body.get("stream", True))
        self._respond(recipe, text, body.get("model", "mock"), schema, stream=stream)

    def _read_json_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return body if isinstance(body, dict) else None

    def _respond(
        self,
        recipe: dict,
        text: str,
        model: str,
        schema: dict | None = None,
        *,
        stream: bool = True,
    ) -> None:
        kind = recipe.get("kind", "stream")
        if kind == "http_503":
            self._send_json(503, {"error": {"message": "service unavailable"}})
            return
        if kind == "timeout":
            time.sleep(recipe.get("delay_ms", 0) / 1000)
        if kind in ("timeout", "empty"):
            if stream:
                self._open_sse()
                self._emit(_DONE_LINE)
            else:
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": ""},
                                "finish_reason": recipe.get("finish_reason", "stop"),
                            }
                        ],
                    },
                )
            return
        if kind == "invalid_json":
            tokens = [{"content": _INVALID_JSON_TEXT}]
        elif kind == "frame_codes":
            payload = _frame_codes_payload(
                text, recipe.get("echo", "exact"), schema
            )
            tokens = [{"content": json.dumps(payload)}]
        elif kind in ("stream", "no_usage", "malformed_chunk"):
            tokens = recipe.get("tokens") or []
        else:
            raise ValueError(f"unknown recipe kind: {kind}")
        if stream:
            self._stream_tokens(recipe, tokens, kind, model)
            return
        delay_ms = recipe.get("delay_ms", 0)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000)
        content = "".join(token.get("content") or "" for token in tokens)
        completion: dict = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": recipe.get("finish_reason", "stop"),
                }
            ],
        }
        usage = recipe.get("usage")
        if kind != "no_usage" and usage:
            completion["usage"] = usage
        self._send_json(200, completion)

    def _stream_tokens(
        self, recipe: dict, tokens: list[dict], kind: str, model: str
    ) -> None:
        self._open_sse()
        delay_ms = recipe.get("delay_ms", 0)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000)
        if kind == "malformed_chunk":
            self._emit(": keep-alive\n\n")
            self._emit(f"data: {_TRUNCATED_DELTA}\n\n")
        for token in tokens:
            self._emit_event(_chunk(model, token))
        self._emit_event(_chunk(model, {}, recipe.get("finish_reason", "stop")))
        usage = recipe.get("usage")
        if kind != "no_usage" and recipe.get("include_usage") and usage:
            self._emit_event(_usage_chunk(model, usage))
        self._emit(_DONE_LINE)

    def _open_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _emit(self, text: str) -> None:
        self.wfile.write(text.encode("utf-8"))
        self.wfile.flush()

    def _emit_event(self, event: dict) -> None:
        self._emit(f"data: {json.dumps(event)}\n\n")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(
    port: int,
    script: MockScript | None = None,
    metrics_adapter: str | None = None,
) -> ThreadingHTTPServer:
    server = _MockServer(("127.0.0.1", port), _MockHandler)
    server.script = script if script is not None else MockScript([])
    server.metrics_adapter = metrics_adapter
    server.requests = []
    server.requests_lock = threading.Lock()
    return server


def serve(port: int, script: MockScript | None = None) -> None:
    server = create_server(port, script)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        server.shutdown()
    finally:
        server.server_close()