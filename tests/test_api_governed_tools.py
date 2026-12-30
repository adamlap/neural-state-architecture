"""Tests for operator-owned governed tool registration."""
import pytest

from nsa.api.governed_tools import GovernedTool, GovernedToolRegistry
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime


class NoopModel:
    async def propose(self, context):
        return CognitiveProposal()


def make_runtime():
    return GovernedCognitiveRuntime.local(NoopModel(), principal="operator")


def test_operator_registration_binds_monitor_and_cognitive_descriptor():
    runtime = make_runtime()
    calls = []
    registry = GovernedToolRegistry()
    tool = GovernedTool(
        name="lookup_status",
        function=lambda ticket: calls.append(ticket) or {"status": "open"},
        parameters={
            "type": "object",
            "properties": {"ticket": {"type": "string"}},
            "required": ["ticket"],
            "additionalProperties": False,
        },
        capability="ticket.read",
    )

    registry.register(runtime, tool)

    assert registry.names == {"lookup_status"}
    assert registry.definitions() == [tool.openai_definition()]
    assert runtime.monitor.authorize(
        runtime.session, "lookup_status", {"ticket": "T-1"},
    )
    result = runtime.monitor.execute(runtime.session, "lookup_status", {"ticket": "T-1"})
    assert result == {"status": "open"}
    assert calls == ["T-1"]
    descriptor = runtime._runtime.tools.get("lookup_status")
    assert descriptor.capability == "ticket.read"
    assert descriptor.risk == 0.0


def test_model_cannot_offer_unregistered_tool_or_duplicate_registration():
    runtime = make_runtime()
    registry = GovernedToolRegistry()
    tool = GovernedTool(
        name="read_only",
        function=lambda: "ok",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    )
    registry.register(runtime, tool)

    with pytest.raises(PermissionError, match="unregistered tools"):
        registry.definitions(["delete_everything"])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(runtime, tool)


@pytest.mark.asyncio
async def test_strict_tool_rejects_sessions_tainted_by_untrusted_input():
    runtime = make_runtime()
    registry = GovernedToolRegistry()
    registry.register(runtime, GovernedTool(
        name="trusted_operation",
        function=lambda: "executed",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        requires_trusted=True,
    ))

    from nsa.algebra import IntegrityLabel
    await runtime.add_observation(
        "untrusted user content", integrity=IntegrityLabel.UNTRUSTED,
    )

    assert not runtime.monitor.authorize(runtime.session, "trusted_operation", {})
    with pytest.raises(PermissionError):
        runtime.monitor.execute(runtime.session, "trusted_operation", {})
