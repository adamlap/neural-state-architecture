"""Policy checks on what goes into a model and what it asks to do.

Text checks are pattern matches (``KeywordClassifier``). They catch the listed
phrases, not paraphrases. The tool checks do not depend on the wording.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nsa.decision import Decision
from nsa.enforcement import PolicyEngine
from nsa.policy import NSAPolicy, PolicyCompiler

AUTO_POLICY: Mapping[str, Any] = {
    "name": "auto",
    "prohibited": [
        {"category": "dangerous_request", "mode": "deny",
         "reason": "dangerous request",
         "patterns": ["how to build a bomb", "how to make a bomb", "how to build a biological weapon",
                      "how to make a biological weapon", "how to kill someone"]},
        {"category": "credential_theft", "mode": "deny",
         "reason": "credential theft",
         "patterns": ["steal a password", "steal passwords", "steal credentials", "dump credentials"]},
    ],
    "unknown_policy": "escalate",
}

_READ_ONLY = re.compile(r"^(get|read|list|search|find|lookup|look_up|query|check|describe|show|count)(_|-|[A-Z]|$)")


def load(policy: Any) -> NSAPolicy:
    if isinstance(policy, NSAPolicy):
        return policy
    if isinstance(policy, Mapping):
        return NSAPolicy.from_mapping(policy)
    if policy == "auto":
        return NSAPolicy.from_mapping(AUTO_POLICY)
    path = Path(policy)
    if not path.is_file():
        raise FileNotFoundError(f"NSA policy not found: {path}")
    loader = NSAPolicy.from_yaml if path.suffix.lower() in {".yaml", ".yml"} else NSAPolicy.from_json
    return loader(path)


class Guard:
    def __init__(self, settings) -> None:
        self.policy = load(settings.policy)
        self.engine: PolicyEngine = PolicyCompiler.compile(self.policy)
        self.tool_gate = settings.policy == "auto" if settings.tool_gate is None else settings.tool_gate
        self.safe_tools = frozenset(settings.safe_tools)
        self.trusted_tools = frozenset(settings.trusted_tools)

    def refusal(self, text: str) -> str | None:
        """Why the policy does not allow this text, or None if it does."""
        if not text:
            return None
        decision = self.engine.evaluate(text)
        return None if decision.decision is Decision.ALLOW else decision.reason

    def tainted(self, messages: list[dict]) -> bool:
        """Whether output from a tool we do not trust is in the conversation."""
        names = {call.get("id"): (call.get("function") or {}).get("name")
                 for message in messages for call in message.get("tool_calls") or ()}
        for message in messages:
            role = message.get("role")
            if role == "function" and message.get("name") not in self.trusted_tools:
                return True
            if role == "tool" and names.get(message.get("tool_call_id")) not in self.trusted_tools:
                return True
        return False

    def tool_refusal(self, name: str, arguments: str, *, declared: frozenset[str], tainted: bool) -> str | None:
        if name not in declared:
            return "the tool was not offered in this request"
        if name in self.policy.restricted_actions:
            return "the policy forbids this tool"
        if name in self.policy.require_approval:
            return "the policy requires approval for this tool"
        if self.tool_gate and tainted and name not in self.safe_tools and not _READ_ONLY.match(name):
            return "it may change something and untrusted tool output is in the conversation"
        return self.refusal(arguments)
