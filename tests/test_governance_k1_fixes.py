"""K1 fixes from docs/NSA_CODE_AUDIT.md: E-03 and E-05."""
import asyncio

import pytest

from nsa.capabilities.gate import CapabilityAccessDenied, CapabilityGate
from nsa.capabilities.model import Capability, CapabilityAuthority
from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveProposal
from nsa.decision import Decision, SecurityDecision
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


def test_without_a_registry_the_authorizer_never_sees_model_risk_claims():
    class Model:
        async def propose(self, context):
            return CognitiveProposal(action_candidates=(ActionCandidate(
                "wipe_disk", risk=0.0, reversible=True, required_capabilities=("read",),
            ),))

    seen = []

    class Recorder:
        def authorize(self, state, action):
            seen.append(action)
            return False

    asyncio.run(UnifiedCognitiveRuntime(Model(), authorizer=Recorder()).step())

    assert [(a.risk, a.reversible, a.required_capabilities) for a in seen] == [(1.0, False, ())]


def test_gate_checks_the_scope_the_caller_names():
    authority = CapabilityAuthority(issuer_id="root").issue(
        Capability("write", "root", "agent", "execute", "project-a", "test"),
    )
    gate = CapabilityGate(authority)
    allow = SecurityDecision(Decision.ALLOW, "p", "ok")

    assert gate.require(allow, "write", lambda: "done", caller="agent", capability_scope="project-a") == "done"
    for kwargs in ({"capability_scope": "project-b"}, {}):
        with pytest.raises(CapabilityAccessDenied):
            gate.require(allow, "write", lambda: "done", caller="agent", **kwargs)
