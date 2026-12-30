"""``openai.OpenAI`` with NSA between your code and the model.

    from nsa.api import OpenAI
    client = OpenAI(mode="performance", security=True, policy="auto")
    client.chat.completions.create(model="qwen2.5:3b", messages=[...])

This is the official SDK's class, so anything that accepts an OpenAI client
accepts it. NSA runs in this process; no server is needed. ``base_url`` and
``api_key`` say where the model is, as usual (default: local Ollama). The other
keyword arguments are the fields of ``Settings``.

For libraries that build their own client, pass ``http_client()``:

    ChatOpenAI(model="qwen2.5:3b", api_key="unused", http_client=http_client(),
               http_async_client=async_http_client())

Needs ``pip install "neural-state-architecture[api]"``.
"""
from __future__ import annotations

import asyncio
from dataclasses import fields

import httpx
import openai

from nsa.api.app import handle
from nsa.api.config import Settings
from nsa.api.engine import Engine

_LOCAL = "http://nsa.local/v1"  # never resolved: the transport answers
_SETTINGS = frozenset(f.name for f in fields(Settings)) - {"upstream", "upstream_api_key", "timeout"}


class _Stream(httpx.SyncByteStream):
    def __init__(self, chunks) -> None:
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        while (chunk := await asyncio.to_thread(next, self.chunks, None)) is not None:
            yield chunk


def _call(engine: Engine, request: httpx.Request):
    headers = {name.lower(): value for name, value in request.headers.items()}
    return handle(engine, request.method, request.url.path, headers, request.read())


class Transport(httpx.BaseTransport):
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        status, content_type, chunks = _call(self.engine, request)
        return httpx.Response(status, headers={"content-type": content_type}, stream=_Stream(chunks))


class AsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        status, content_type, chunks = await asyncio.to_thread(_call, self.engine, request)
        return httpx.Response(status, headers={"content-type": content_type}, stream=_AsyncStream(chunks))


def _engine(base_url, api_key, settings: dict) -> Engine:
    return Engine(Settings(upstream=str(base_url) if base_url else "", upstream_api_key=api_key, **settings))


def http_client(*, base_url: str | None = None, api_key: str | None = None, **settings) -> httpx.Client:
    """An ``httpx.Client`` that answers OpenAI requests with NSA."""
    return httpx.Client(transport=Transport(_engine(base_url, api_key, settings)), timeout=None)


def async_http_client(*, base_url: str | None = None, api_key: str | None = None,
                      **settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=AsyncTransport(_engine(base_url, api_key, settings)), timeout=None)


def _arguments(base_url, api_key, session, options: dict, factory, transport) -> dict:
    """Arguments for the SDK constructor: route its requests to NSA."""
    supplied = options.get("http_client")
    if supplied is not None and isinstance(getattr(supplied, "_transport", None), transport):
        # The SDK is copying this client (``with_options``); it is already routed.
        return {**options, "base_url": base_url, "api_key": api_key}
    settings = {name: options.pop(name) for name in list(options) if name in _SETTINGS}
    if supplied is not None:
        raise TypeError("NSA supplies http_client itself")
    headers = dict(options.pop("default_headers", None) or {})
    if session:
        headers["X-NSA-Session"] = session
    timeout = options.get("timeout")
    if isinstance(timeout, (int, float)):
        settings["timeout"] = float(timeout)
    client = factory(transport=transport(_engine(base_url, api_key, settings)), timeout=None)
    return {**options, "base_url": _LOCAL, "api_key": "in-process", "http_client": client,
            "default_headers": headers}


class OpenAI(openai.OpenAI):
    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 session: str | None = None, **options) -> None:
        super().__init__(**_arguments(base_url, api_key, session, options, httpx.Client, Transport))


class AsyncOpenAI(openai.AsyncOpenAI):
    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 session: str | None = None, **options) -> None:
        super().__init__(**_arguments(base_url, api_key, session, options, httpx.AsyncClient, AsyncTransport))
