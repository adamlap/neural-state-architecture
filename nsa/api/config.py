"""Settings shared by the in-process client and the server."""
from __future__ import annotations

import os
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("performance", "intelligence")
DEFAULT_UPSTREAM = "http://localhost:11434/v1"  # Ollama
_BUDGETS = {"performance": 3000, "intelligence": 12000}
_RECALL = {"performance": 8, "intelligence": 24}


@dataclass
class Settings:
    """How NSA treats each request.

    ``upstream`` is the OpenAI-compatible endpoint that runs the model.

    ``security`` turns the policy checks on or off. ``policy`` is ``"auto"``
    for the built-in policy, or a JSON/YAML path, a mapping or an ``NSAPolicy``.
    ``tool_gate`` withholds tool calls that may change something once tool output,
    which NSA cannot trust, is in the conversation. It defaults to on with the
    automatic policy and off with your own. Tools named like ``get_x`` or
    ``search_x`` count as read-only; list others in ``safe_tools``, and tools
    whose output you trust in ``trusted_tools``.

    ``mode`` is ``"performance"`` or ``"intelligence"``. Both keep the recent turns
    and recall what matches from older ones, within ``max_context_tokens``
    (estimated as four characters a token). Intelligence recalls more, keeps each
    session on disk under ``data_dir``, uses ``deep_model`` if given and, with
    ``review``, asks the model to check its draft before answering.
    """

    upstream: str = ""
    upstream_api_key: str | None = None
    model: str | None = None
    deep_model: str | None = None
    mode: str = "performance"
    security: bool = True
    policy: Any = "auto"
    tool_gate: bool | None = None
    safe_tools: Collection[str] = ()
    trusted_tools: Collection[str] = ()
    max_context_tokens: int | None = None
    recall: int | None = None
    review: bool | None = None
    data_dir: str | os.PathLike | None = None
    timeout: float = 600.0

    def __post_init__(self) -> None:
        self.upstream = (self.upstream or os.environ.get("NSA_UPSTREAM") or DEFAULT_UPSTREAM).rstrip("/")
        if not self.upstream.startswith(("http://", "https://")):
            raise ValueError("upstream must be an http:// or https:// URL")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if self.max_context_tokens is not None and self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be positive")
        if self.recall is not None and self.recall < 1:
            raise ValueError("recall must be positive")
        for name in ("safe_tools", "trusted_tools"):
            if isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a list of tool names")
        self.data_dir = Path(self.data_dir or os.environ.get("NSA_DATA_DIR") or Path.home() / ".nsa")

    def budget(self, mode: str) -> int:
        return self.max_context_tokens or _BUDGETS[mode]

    def recall_limit(self, mode: str) -> int:
        return self.recall or _RECALL[mode]

    def reviews(self, mode: str) -> bool:
        return mode == "intelligence" if self.review is None else self.review and mode == "intelligence"
