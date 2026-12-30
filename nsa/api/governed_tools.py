"""Operator-owned tool registration for governed cognitive runtimes.

A model or API request may propose a registered tool, but cannot create a
binding or grant. This module is deliberately a small operator-side boundary:
it binds a callable in the reference monitor and publishes a matching immutable
descriptor to the cognitive runtime. It does not expose registration to models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from nsa.cognition.tools import ToolSpec
from nsa.core.capabilities import TrustTier
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime


@dataclass(frozen=True)
class GovernedTool:
    """One operator-approved function and its public OpenAI tool declaration."""

    name: str
    function: Callable[..., Any]
    parameters: Mapping[str, Any]
    capability: str | None = None
    risk: float = 0.0
    reversible: bool = True
    requires_trusted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be non-empty")
        if not callable(self.function):
            raise TypeError("tool function must be callable")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("tool parameters must be a JSON schema object")
        if self.parameters.get("type") != "object":
            raise ValueError("tool parameters schema must have type='object'")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("tool risk must be in [0, 1]")
        if self.capability is not None and (not isinstance(self.capability, str) or not self.capability.strip()):
            raise ValueError("capability must be a non-empty string")

    @property
    def capability_id(self) -> str:
        return self.capability or self.name

    def openai_definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"Operator-registered NSA capability: {self.capability_id}",
                "parameters": dict(self.parameters),
            },
        }


class GovernedToolRegistry:
    """Register tools with one runtime using operator authority, never model input.

    The caller must be trusted application setup code. A session's untrusted
    request cannot call this API. Every binding is installed in both the
    reference monitor (execution authority) and the CCE descriptor registry
    (trusted risk/capability metadata).
    """

    def __init__(self) -> None:
        self._tools: dict[str, GovernedTool] = {}

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def register(self, runtime: GovernedCognitiveRuntime, tool: GovernedTool) -> None:
        if not isinstance(runtime, GovernedCognitiveRuntime):
            raise TypeError("runtime must be GovernedCognitiveRuntime")
        if not isinstance(tool, GovernedTool):
            raise TypeError("tool must be GovernedTool")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")

        principal = runtime.monitor.registry.principal_of(runtime.session)
        # Install execution binding first; publish descriptor and grant only
        # after the monitor accepts the operator-side registration.
        runtime.monitor.register_tool(
            tool.name, tool.function, requires_trusted=tool.requires_trusted,
        )
        runtime.monitor.allow_tool(principal, tool.name)
        runtime._runtime.tools.register(ToolSpec(
            name=tool.name,
            capability=tool.capability_id,
            risk=tool.risk,
            reversible=tool.reversible,
            side_effect=not tool.reversible,
            required_trust=(
                TrustTier.T3_SIDE_EFFECTS if not tool.reversible else TrustTier.T2_REVERSIBLE
            ),
            provenance_required=tool.requires_trusted,
        ))
        self._tools[tool.name] = tool

    def definitions(self, requested: list[str] | None = None) -> list[dict[str, Any]]:
        """Return declarations for registered tools only; reject unknown names."""
        names = list(self._tools) if requested is None else requested
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            raise TypeError("requested tool names must be a list of strings")
        if len(names) != len(set(names)):
            raise ValueError("duplicate tool names are not allowed")
        unknown = set(names) - self._tools.keys()
        if unknown:
            raise PermissionError(f"unregistered tools cannot be offered: {sorted(unknown)}")
        return [self._tools[name].openai_definition() for name in names]

    def get(self, name: str) -> GovernedTool | None:
        return self._tools.get(name)


__all__ = ["GovernedTool", "GovernedToolRegistry"]
