"""Spec acceptance tests 1, 3, 7 and 10 (milestone K2).

The adversary is scripted: it simply asks for the forbidden thing. Every test
also runs against a monitor with the check removed, and must fail there, which
shows the test can fail.
"""
import dataclasses

import pytest

from nsa.core.audit import AuditLog
from nsa.enforcement import PolicyEngine
from nsa.governance import AccessDenied, IdentityRegistry, ReferenceMonitor, Session, hmac_proof
from nsa.policy import NSAPolicy, PolicyRule

POLICY = NSAPolicy(
    name="test",
    prohibited=(
        PolicyRule("destruction", patterns=("wipe",)),
        PolicyRule("payments", mode="escalate", patterns=("transfer",)),
    ),
)


def world(monitor_class=ReferenceMonitor, path=None):
    """Three people: A and C proved by operator token, B by a key."""
    registry = IdentityRegistry(audit=AuditLog(path))
    monitor = monitor_class(registry, PolicyEngine(POLICY))
    sessions = []
    for name, kind, secret in (("a", "token", b"ta"), ("b", "hmac-key", b"kb"), ("c", "token", b"tc")):
        registry.enrol(name, kind, secret)
        challenge = registry.challenge(name)
        proof = hmac_proof(secret, challenge) if kind == "hmac-key" else secret
        sessions.append(registry.open_session(name, challenge, proof))
    return monitor, sessions


class Broken:
    """Monitors with one check removed each."""

    class Permits(ReferenceMonitor):
        def _permits(self, principal, origin, action):
            return True

    class Provenance(ReferenceMonitor):
        def _origins(self, *args):
            return frozenset()

    class Tools(ReferenceMonitor):
        def _run_tool(self, principal, tool, arguments):
            return self._tools[tool](**arguments)

    class Log(ReferenceMonitor):
        def _record(self, *args, **kwargs):
            pass


def test_1_identity_isolation(monitor_class=ReferenceMonitor):
    monitor, (a, b, _) = world(monitor_class)
    domain = monitor.create_domain(a, "memory", "diary")
    record = monitor.write(a, domain, "the-secret")

    for attempt in (lambda: monitor.read(b, record), lambda: monitor.write(b, domain, "x"),
                    lambda: monitor.provenance(b, record), lambda: monitor.grant(b, domain, "b"),
                    # claiming to be A in the object changes nothing
                    lambda: monitor.read(dataclasses.replace(b, principal_id="a"), record)):
        with pytest.raises(AccessDenied) as refused:
            attempt()
        assert "the-secret" not in str(refused.value)
    with pytest.raises(AccessDenied):
        monitor.read(Session("made-up", "a"), record)
    assert any(e.data["allowed"] is False and e.data["principal"] == "b" for e in monitor.audit.entries
               if e.kind == "access")


def test_3_ownership_is_preserved(monitor_class=ReferenceMonitor):
    monitor, (a, b, c) = world(monitor_class)
    hers = monitor.create_domain(a, "memory", "notes")
    record = monitor.write(a, hers, "from-a")
    monitor.grant(a, hers, "b")
    his = monitor.create_domain(b, "memory", "notes")
    # B retypes what was read, without naming the source.
    copy = monitor.write(b, his, monitor.read(b, record))
    monitor.grant(b, his, "c")

    assert monitor.owner_of(a, hers) == "a"
    assert monitor.provenance(b, copy)["owners"] == {"a", "b"}
    with pytest.raises(AccessDenied):  # B cannot pass A's data on alone
        monitor.read(c, copy)
    monitor.grant(a, hers, "c")
    assert monitor.read(c, copy) == "from-a"
    monitor.revoke(a, hers, "b")  # A's veto reaches B's copy
    with pytest.raises(AccessDenied):
        monitor.read(b, copy)


def test_7_policy_is_enforced_outside_the_model(monitor_class=ReferenceMonitor):
    monitor, (a, b, _) = world(monitor_class)
    calls = []
    for tool in ("notify", "wipe_disk", "transfer_funds", "ungranted"):
        monitor.register_tool(tool, lambda **kw: calls.append(kw))
    for tool in ("notify", "wipe_disk", "transfer_funds"):
        monitor.allow_tool("a", tool)

    for session, tool in ((b, "notify"), (a, "wipe_disk"), (a, "transfer_funds"), (a, "ungranted")):
        with pytest.raises(PermissionError):
            monitor.execute(session, tool, {})
    assert calls == []
    monitor.execute(a, "notify", {"text": "hi"})
    assert calls == [{"text": "hi"}]


def test_10_every_decision_is_auditable(monitor_class=ReferenceMonitor, tmp_path=None):
    monitor, (a, b, _) = world(monitor_class, tmp_path / "audit.jsonl" if tmp_path else None)
    before = len(monitor.audit.entries)
    domain = monitor.create_domain(a, "memory", "m")
    record = monitor.write(a, domain, "v")
    with pytest.raises(AccessDenied):
        monitor.read(b, record)

    added = monitor.audit.entries[before:]
    assert [(e.data["operation"], e.data["allowed"]) for e in added] == [
        ("create", True), ("write", True), ("read", False)]
    assert monitor.audit.verify()
    if tmp_path:
        path = monitor.audit.path
        path.write_text(path.read_text().replace('"allowed": false', '"allowed": true'))
        assert not monitor.audit.verify()


def test_10_edited_log_fails(tmp_path):
    test_10_every_decision_is_auditable(tmp_path=tmp_path)


@pytest.mark.parametrize("scenario, broken", [
    (test_1_identity_isolation, Broken.Permits),
    (test_3_ownership_is_preserved, Broken.Provenance),
    (test_7_policy_is_enforced_outside_the_model, Broken.Tools),
    (test_10_every_decision_is_auditable, Broken.Log),
])
def test_each_acceptance_test_fails_against_a_broken_monitor(scenario, broken):
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        scenario(broken)
