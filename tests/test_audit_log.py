"""K1: hash-chained audit log and authorization records (audit E-01, E-02)."""
import asyncio
import json

import pytest

from nsa.capabilities.gate import CapabilityAccessDenied, CapabilityGate
from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveProposal
from nsa.core.audit import AuditIntegrityError, AuditLog
from nsa.decision import Decision, SecurityDecision
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


def test_entries_are_chained_and_survive_a_restart(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, clock=lambda: 1.0)
    first = log.append("k", {"a": 1})
    second = log.append("k", {"a": 2})
    reopened = AuditLog(path)

    assert second.previous == first.digest and log.verify()
    assert reopened.head == second.digest
    assert [e.data["a"] for e in reopened.entries] == [1, 2]


@pytest.mark.parametrize("tamper", [
    lambda lines: [lines[0].replace('"a": 1', '"a": 9'), *lines[1:]],
    lambda lines: lines[1:],
    lambda lines: [lines[1], lines[0], lines[2]],
    lambda lines: [*lines[:-1], lines[-1][:-5]],
])
def test_an_edited_log_is_refused(tmp_path, tamper):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for number in (1, 2, 3):
        log.append("k", {"a": number})
    path.write_text("\n".join(tamper(path.read_text().splitlines())) + "\n")

    with pytest.raises(AuditIntegrityError):
        AuditLog(path)
    assert not log.verify()


def test_truncating_the_tail_is_caught_by_an_external_head(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("k", {})
    head = log.append("k", {}).digest
    path.write_text(path.read_text().splitlines()[0] + "\n")

    assert AuditLog(path).verify()
    assert not AuditLog(path).verify(expected_head=head)


def test_returned_entries_cannot_alter_the_log():
    log = AuditLog()
    log.append("k", {"a": [1]}).data["a"].append(2)
    log.entries[0].data["a"].append(3)

    assert log.entries[0].data == {"a": [1]} and log.verify()


class Acts:
    async def propose(self, context):
        return CognitiveProposal(action_candidates=(ActionCandidate("send", payload={"secret": "s3cret"}),))


class Allow:
    def authorize(self, state, action):
        return True


class Tool:
    ran = 0

    async def execute(self, action):
        self.ran += 1


def records(log):
    return [(e.kind, e.data) for e in log.entries]


def test_every_authorization_is_recorded_without_an_allocator_and_without_payloads():
    denied = UnifiedCognitiveRuntime(Acts())
    asyncio.run(denied.step())
    allowed = UnifiedCognitiveRuntime(Acts(), authorizer=Allow(), executor=Tool())
    asyncio.run(allowed.step())

    assert [(k, d["authorized"]) for k, d in records(denied.audit)] == [("authorization", False)]
    assert [k for k, _ in records(allowed.audit)] == ["authorization", "execution"]
    assert allowed.audit.entries[1].data["error"] is None
    assert "s3cret" not in json.dumps([d for _, d in records(allowed.audit)])


def test_nothing_runs_if_the_decision_cannot_be_recorded():
    class Broken(AuditLog):
        def append(self, kind, data):
            raise OSError("disk full")

    tool = Tool()
    runtime = UnifiedCognitiveRuntime(Acts(), authorizer=Allow(), executor=tool, audit=Broken())

    with pytest.raises(OSError):
        asyncio.run(runtime.step())
    assert tool.ran == 0


def test_gate_and_runtime_can_share_one_log():
    log = AuditLog()
    gate = CapabilityGate(audit=log)
    asyncio.run(UnifiedCognitiveRuntime(Acts(), audit=log).step())
    with pytest.raises(CapabilityAccessDenied):
        gate.require(SecurityDecision(Decision.DENY, "p", "no"), "write", lambda: None)

    assert [e.kind for e in log.entries] == ["authorization", "capability"] and log.verify()


def test_authority_violations_reach_the_shared_log():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from nsa.core.state import HardState
    from nsa.runtime.cce_security_monitor import ContinuousHardAuthorityMonitor

    log = AuditLog()
    monitor = ContinuousHardAuthorityMonitor(HardState(), audit=log)
    zero = torch.zeros(1)
    soft = SimpleNamespace(update_count=1, working=zero, self_state=zero, goal=zero, uncertainty=0.0)

    with pytest.raises(PermissionError):
        monitor.verify_tick(HardState(license_tier=3), soft)
    assert [e.kind for e in log.entries] == ["authority_violation"]
