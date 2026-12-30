"""NSA behind the OpenAI API: in your process, or as a server (``nsa serve``).

The server needs only the standard library. ``OpenAI`` and ``AsyncOpenAI`` need
the ``openai`` package and load on first use.
"""
from __future__ import annotations

from importlib import import_module

from nsa.api.config import Settings
from nsa.api.engine import APIError, Engine, GovernedChatAdapter
from nsa.api.server import make_server

_CLIENT = ("OpenAI", "AsyncOpenAI", "http_client", "async_http_client")
_RUNTIME_ADAPTER = ("LocalGovernedChatAdapter", "OpenAICompatibleCognitiveModel")


def __getattr__(name: str):
    if name in _CLIENT:
        return getattr(import_module("nsa.api.client"), name)
    if name in _RUNTIME_ADAPTER:
        return getattr(import_module("nsa.api.runtime_adapter"), name)
    raise AttributeError(f"module 'nsa.api' has no attribute {name!r}")


__all__ = [
    "APIError", "AsyncOpenAI", "Engine", "GovernedChatAdapter", "LocalGovernedChatAdapter",
    "OpenAI", "OpenAICompatibleCognitiveModel", "Settings", "async_http_client", "http_client",
    "make_server",
]
