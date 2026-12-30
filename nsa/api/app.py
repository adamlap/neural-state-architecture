"""HTTP routes, shared by the server and the in-process client."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Mapping
from urllib.parse import quote

from nsa.api.engine import APIError, Engine

logger = logging.getLogger("nsa.api")
Response = tuple[int, str, Iterator[bytes]]


def _json(payload: dict, status: int = 200) -> Response:
    return status, "application/json", iter([json.dumps(payload).encode()])


def _events(chunks: Iterator[dict]) -> Iterator[bytes]:
    try:
        for chunk in chunks:
            yield b"data: " + json.dumps(chunk).encode() + b"\n\n"
    except Exception as error:  # headers are gone, so report inside the stream
        logger.exception("stream failed")
        yield b"data: " + json.dumps({"error": {"message": str(error)}}).encode() + b"\n\n"
        return
    yield b"data: [DONE]\n\n"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _ollama_messages(messages) -> list:
    """Ollama sends tool arguments as objects and no call ids; OpenAI wants both."""
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise APIError(400, "'messages' must be a list of objects")
    converted, pending = [], []
    for number, message in enumerate(messages):
        message = dict(message)
        if message.get("images"):
            raise APIError(400, "images are not supported on /api/chat; use /v1/chat/completions")
        if message.get("tool_calls"):
            calls = []
            for i, call in enumerate(message["tool_calls"]):
                function = dict(call.get("function") or {})
                if not isinstance(function.get("arguments"), str):
                    function["arguments"] = json.dumps(function.get("arguments") or {})
                calls.append({"id": f"call_{number}_{i}", "type": "function", "function": function})
            message["tool_calls"] = calls
            pending = [call["id"] for call in calls]
        elif message.get("role") == "tool" and not message.get("tool_call_id"):
            message["tool_call_id"] = pending.pop(0) if pending else f"call_{number}"
        converted.append(message)
    return converted


def _ollama_chat(engine: Engine, body: dict, session, mode) -> Response:
    request = {"model": body.get("model"), "messages": _ollama_messages(body.get("messages")),
               "nsa": body.get("nsa")}
    if body.get("tools"):
        request["tools"] = body["tools"]
    for theirs, ours in (("temperature", "temperature"), ("top_p", "top_p"), ("seed", "seed"),
                         ("stop", "stop"), ("num_predict", "max_tokens")):
        value = (body.get("options") or {}).get(theirs)
        if value is not None:
            request[ours] = value
    if body.get("format") == "json":
        request["response_format"] = {"type": "json_object"}
    reply = engine.chat(request, session=session, mode=mode)
    message = dict(reply["choices"][0]["message"])
    message["content"] = message.get("content") or ""
    for call in message.get("tool_calls") or ():
        try:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        except (ValueError, TypeError, KeyError):
            pass
    payload = {"model": reply.get("model"), "created_at": _now(), "message": message, "done": True,
               "done_reason": reply["choices"][0].get("finish_reason", "stop"), "nsa": reply["nsa"]}
    if body.get("stream", True):  # Ollama streams unless told not to
        lines = [{**payload, "done": False}, {**payload, "message": {"role": "assistant", "content": ""}}]
        return 200, "application/x-ndjson", iter([(json.dumps(line) + "\n").encode() for line in lines])
    return _json(payload)


def handle(engine: Engine, method: str, path: str, headers: Mapping[str, str], body: bytes) -> Response:
    """``headers`` keys must be lower case."""
    path = path.split("?", 1)[0].rstrip("/") or "/"
    session, mode = headers.get("x-nsa-session"), headers.get("x-nsa-mode")
    try:
        data = {}
        if method == "POST":
            try:
                data = json.loads(body or b"{}")
            except ValueError:
                raise APIError(400, "the body is not valid JSON") from None
            if not isinstance(data, dict):
                raise APIError(400, "the body must be a JSON object")
        if method == "POST" and path == "/v1/chat/completions":
            result = engine.chat(data, session=session, mode=mode)
            if isinstance(result, dict):
                return _json(result)
            return 200, "text/event-stream", _events(result)
        if method == "POST" and path == "/api/chat":
            return _ollama_chat(engine, data, session, mode)
        if method == "POST" and path == "/v1/embeddings":
            return _json(engine.call("/embeddings", data))
        if method == "GET" and path == "/v1/models":
            models = engine.call("/models")
            models["data"] = [{"id": "nsa", "object": "model", "created": 0, "owned_by": "nsa"},
                              *(models.get("data") or [])]
            return _json(models)
        if method == "GET" and path.startswith("/v1/models/"):
            return _json(engine.call("/models/" + quote(path.removeprefix("/v1/models/"), safe=":")))
        if method == "GET" and path == "/api/tags":
            names = ["nsa", *(item["id"] for item in engine.call("/models").get("data") or ())]
            return _json({"models": [{"name": name, "model": name} for name in names]})
        if method == "POST" and path == "/api/show":
            return _json({"details": {"family": "nsa"}, "capabilities": ["completion", "tools"]})
        if method == "GET" and path == "/api/version":
            return _json({"version": "0.8.0"})
        if method == "GET" and path in ("/", "/health"):
            settings = engine.settings
            return _json({"status": "ok", "mode": settings.mode, "security": settings.security,
                          "model": settings.model})
        raise APIError(404, f"NSA does not serve {method} {path}")
    except APIError as error:
        return _json(error.body, error.status)
    except Exception as error:
        logger.exception("request failed")
        return _json(APIError(500, f"{type(error).__name__}: {error}", "server_error").body, 500)
