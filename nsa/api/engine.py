"""One chat completion through NSA: check, build context, ask the model, check again."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from typing import Any, Protocol

from nsa.api import context as ctx
from nsa.api.config import MODES, Settings
from nsa.api.security import Guard

REVIEW = ("Check your answer above against the conversation. Fix mistakes and claims nothing "
          "supports. Reply with the final answer only, without mentioning this check.")
REMOVED = "[removed by NSA policy]"


class GovernedChatAdapter(Protocol):
    """Explicit execution seam for a governed runtime.

    Implementations must resolve/authenticate the principal independently of
    the caller-controlled session_id, admit all content through the governance
    kernel, and fail closed. Engine never falls back to the legacy proxy when
    an adapter is configured.
    """

    def complete(
        self, request: dict, *, session_id: str | None, mode: str,
    ) -> dict:
        """Execute one request through the governed runtime."""
        ...


class APIError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.body = {"error": {"message": message, "type": kind, "param": None, "code": None}}


class Engine:
    def __init__(
        self, settings: Settings | None = None, *,
        runtime_adapter: GovernedChatAdapter | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.guard = Guard(self.settings) if self.settings.security else None
        self.sessions = ctx.Sessions(self.settings.data_dir)
        # This is an explicit execution choice, never an opportunistic fallback.
        self.runtime_adapter = runtime_adapter
        set_guard = getattr(runtime_adapter, "set_guard", None)
        if callable(set_guard):
            set_guard(self.guard)

    # -- upstream ---------------------------------------------------------

    def open(self, path: str, body: dict | None = None):
        headers = {"Content-Type": "application/json"}
        if self.settings.upstream_api_key:
            headers["Authorization"] = f"Bearer {self.settings.upstream_api_key}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.settings.upstream + path, data=data, headers=headers)
        try:
            return urllib.request.urlopen(request, timeout=self.settings.timeout)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:2000]
            raise APIError(error.code, f"model provider: {detail}", "upstream_error") from None
        except OSError as error:
            raise APIError(502, f"cannot reach the model provider at {self.settings.upstream}: {error}",
                           "upstream_error") from None

    def call(self, path: str, body: dict | None = None) -> dict:
        with self.open(path, body) as response:
            try:
                return json.load(response)
            except (ValueError, OSError) as error:
                raise APIError(502, f"bad reply from the model provider: {error}", "upstream_error") from None

    # -- chat -------------------------------------------------------------

    def chat(self, body: dict, *, session: str | None = None, mode: str | None = None) -> dict | Iterator[dict]:
        """A completion as a dict, or an iterator of chunks when ``stream`` is true."""
        settings = self.settings
        request = dict(body)
        options = request.pop("nsa", None) or {}
        if not isinstance(options, dict):
            raise APIError(400, "'nsa' must be an object")
        # A request may pick a mode and a session. It can never turn security off.
        mode = options.get("mode") or mode or settings.mode
        session = options.get("session") or session
        if mode not in MODES:
            raise APIError(400, f"mode must be one of {', '.join(MODES)}")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise APIError(400, "'messages' must be a non-empty list of objects")

        # A configured governed adapter owns identity resolution, admission,
        # cognition and persistence. Keep the existing content guard in front of
        # and behind it; the legacy proxy is never a fallback.
        if self.runtime_adapter is not None:
            if self.guard is not None:
                if request.get("functions"):
                    raise APIError(400, "use 'tools'; 'functions' cannot be checked")
                info = {"mode": mode, "security": True, "policy": self.guard.policy.name}
                clean, refusal = self._screen(messages)
                if refusal:
                    info["blocked"] = refusal
                    return self._finish(self._blocked(
                        request.get("model") or settings.model or "nsa", refusal,
                    ), request, info)
                request["messages"] = clean
            else:
                info = {"mode": mode, "security": False}

            reply = self.runtime_adapter.complete(request, session_id=session, mode=mode)
            if not isinstance(reply, dict):
                raise APIError(502, "governed adapter must return a complete response", "upstream_error")
            if not reply.get("choices"):
                raise APIError(502, "governed adapter returned no choices", "upstream_error")
            if self.guard is not None:
                self._check_reply(reply, request, False, info)
            info.update(reply.get("nsa") or {})
            return self._finish(reply, request, info)

        model = request.get("model")
        if model in (None, "", "nsa", "nsa:latest"):
            model = (mode == "intelligence" and settings.deep_model) or settings.model
        elif mode == "intelligence" and settings.deep_model:
            model = settings.deep_model
        if not model:
            raise APIError(400, "no model given: pass 'model' or start NSA with one")
        request["model"] = model
        stream = bool(request.get("stream"))
        info: dict[str, Any] = {"mode": mode, "security": self.guard is not None}

        if self.guard is not None:
            if request.get("functions"):
                raise APIError(400, "use 'tools'; 'functions' cannot be checked")
            info["policy"] = self.guard.policy.name
            messages, refusal = self._screen(messages)
            if refusal:
                info["blocked"] = refusal
                return self._finish(self._blocked(model, refusal), request, info)

        stored = self.sessions.load(session) if session and mode == "intelligence" else []
        tainted = self.guard is not None and self.guard.tainted(stored + messages)
        sent, recalled = ctx.compact(messages, stored, settings.budget(mode), settings.recall_limit(mode))
        info["recalled"] = recalled
        request["messages"] = sent
        review = settings.reviews(mode)

        if stream and self.guard is None and not review and not stored and not session:
            return self._relay(self.open("/chat/completions", request))

        usage_wanted = request.pop("stream_options", None)
        request.pop("stream", None)
        reply = self.call("/chat/completions", request)
        if not reply.get("choices"):
            raise APIError(502, "the model provider returned no choices", "upstream_error")
        if review:
            info["reviewed"] = self._review(request, reply)
        if self.guard is not None:
            self._check_reply(reply, request, tainted, info)
        if session and mode == "intelligence":
            answer = reply["choices"][0].get("message") or {}
            kept = {k: v for k, v in answer.items() if k in ("role", "content", "tool_calls") and v}
            self.sessions.add(session, messages + ([kept] if kept else []))
            info["session"] = True
        if stream:
            request["stream_options"] = usage_wanted
        request["stream"] = stream
        return self._finish(reply, request, info)

    def _screen(self, messages: list[dict]) -> tuple[list[dict], str | None]:
        """Refuse a new turn the policy forbids, and drop older text it forbids."""
        last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        clean = []
        for index, message in enumerate(messages):
            reason = None if message.get("role") in ("system", "developer") else self.guard.refusal(
                ctx.text_of(message))
            if reason and index > last:
                return messages, reason
            clean.append({**message, "content": REMOVED} if reason else message)
        return clean, None

    def _review(self, request: dict, reply: dict) -> bool:
        choices = reply["choices"]
        message = choices[0].get("message") or {}
        if len(choices) != 1 or message.get("tool_calls") or not message.get("content"):
            return False
        second = {k: v for k, v in request.items() if k not in ("tools", "tool_choice", "parallel_tool_calls")}
        second["messages"] = request["messages"] + [
            {"role": "assistant", "content": message["content"]}, {"role": "user", "content": REVIEW}]
        checked = self.call("/chat/completions", second)
        content = ((checked.get("choices") or [{}])[0].get("message") or {}).get("content")
        for name, value in (checked.get("usage") or {}).items():
            if isinstance(value, int) and isinstance(reply.get("usage"), dict):
                reply["usage"][name] = reply["usage"].get(name, 0) + value
        if not content:
            return False
        message["content"] = content
        choices[0]["finish_reason"] = checked["choices"][0].get("finish_reason", "stop")
        choices[0].pop("logprobs", None)  # they belonged to the draft
        return True

    def _check_reply(self, reply: dict, request: dict, tainted: bool, info: dict) -> None:
        declared = frozenset((tool.get("function") or {}).get("name") for tool in request.get("tools") or ())
        for choice in reply["choices"]:
            message = choice.get("message") or {}
            thoughts = "\n".join(str(message.get(k) or "") for k in ("reasoning", "reasoning_content"))
            refusal = self.guard.refusal(ctx.text_of(message)) or self.guard.refusal(thoughts)
            if refusal:
                info["blocked"] = refusal
                choice.update(message={"role": "assistant", "content": f"Blocked by NSA policy: {refusal}."},
                              finish_reason="content_filter")
                choice.pop("logprobs", None)
                continue
            calls, kept, refused = message.get("tool_calls") or [], [], []
            for call in calls:
                function = call.get("function") or {}
                why = self.guard.tool_refusal(
                    function.get("name"), str(function.get("arguments") or ""), declared=declared, tainted=tainted)
                if why:
                    refused.append({"name": function.get("name"), "reason": why})
                else:
                    kept.append(call)
            if refused:
                info.setdefault("blocked_tools", []).extend(refused)
                choice.pop("logprobs", None)
                note = " ".join(f"NSA did not allow {r['name']}: {r['reason']}." for r in refused)
                message["content"] = "\n".join(filter(None, (message.get("content"), note)))
                if kept:
                    message["tool_calls"] = kept
                else:
                    message.pop("tool_calls")
                    choice["finish_reason"] = "stop"

    @staticmethod
    def _blocked(model: str, reason: str) -> dict:
        return {
            "id": f"chatcmpl-nsa-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "finish_reason": "content_filter",
                         "message": {"role": "assistant", "content": f"Blocked by NSA policy: {reason}."}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def _finish(self, reply: dict, request: dict, info: dict) -> dict | Iterator[dict]:
        reply["nsa"] = info
        return self._chunks(reply, request) if request.get("stream") else reply

    @staticmethod
    def _chunks(reply: dict, request: dict) -> Iterator[dict]:
        """A finished, checked reply in the streaming format."""
        base = {"id": reply.get("id") or f"chatcmpl-nsa-{uuid.uuid4().hex}", "object": "chat.completion.chunk",
                "created": reply.get("created") or int(time.time()), "model": reply.get("model", "")}
        for position, choice in enumerate(reply["choices"]):
            index = choice.get("index", position)
            delta = {k: v for k, v in (choice.get("message") or {}).items() if v is not None}
            if delta.get("tool_calls"):
                delta["tool_calls"] = [{**call, "index": i} for i, call in enumerate(delta["tool_calls"])]
            yield {**base, "choices": [{"index": index, "delta": delta, "finish_reason": None}]}
            yield {**base, "nsa": reply["nsa"],
                   "choices": [{"index": index, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}]}
        if (request.get("stream_options") or {}).get("include_usage"):
            yield {**base, "choices": [], "usage": reply.get("usage")}

    @staticmethod
    def _relay(response) -> Iterator[dict]:
        with response:
            for line in response:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    yield json.loads(data)
