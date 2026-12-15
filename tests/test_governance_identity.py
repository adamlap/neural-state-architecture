"""Identity proofs, sessions and ways around the monitor."""
import hashlib
import subprocess
import sys

import pytest

from nsa.capabilities.gate import CapabilityAccessDenied, CapabilityGate
from nsa.decision import Decision, SecurityDecision
from nsa.governance import AccessDenied, IdentityRegistry, ReferenceMonitor, hmac_proof
from nsa.enforcement import PolicyEngine
from nsa.policy import NSAPolicy


def test_a_challenge_works_once_and_only_for_its_principal():
    registry = IdentityRegistry()
    registry.enrol("a", "hmac-key", b"ka")
    registry.enrol("b", "hmac-key", b"kb")
    challenge = registry.challenge("a")
    proof = hmac_proof(b"ka", challenge)

    with pytest.raises(AccessDenied):
        registry.open_session("b", challenge, hmac_proof(b"kb", challenge))
    with pytest.raises(AccessDenied):  # that attempt used the challenge up
        registry.open_session("a", challenge, proof)


@pytest.mark.parametrize("principal, proof", [("a", b"wrong"), ("nobody", b"x")])
def test_bad_proofs_and_unknown_principals_look_the_same(principal, proof):
    registry = IdentityRegistry()
    registry.enrol("a", "token", b"right")

    with pytest.raises(AccessDenied, match="^authentication failed$"):
        registry.open_session(principal, registry.challenge(principal), proof)


def test_another_kind_of_key_plugs_in_without_changing_the_registry():
    class PublicKeyStandIn:
        """Shape of a signature scheme: the registry holds only public material."""

        kind = "signature"

        def credential(self, material):
            return material

        def verify(self, stored, challenge, proof):
            return proof == hashlib.sha256(stored + challenge).digest()

    registry = IdentityRegistry(verifiers=(PublicKeyStandIn(),))
    registry.enrol("a", "signature", b"public")
    challenge = registry.challenge("a")
    session = registry.open_session("a", challenge, hashlib.sha256(b"public" + challenge).digest())

    assert registry.principal_of(session) == "a"
    with pytest.raises(ValueError):
        registry.enrol("b", "token", b"t")


def test_sessions_end_on_expiry_and_revocation():
    now = [0.0]
    registry = IdentityRegistry(clock=lambda: now[0], session_seconds=10)
    registry.enrol("a", "token", b"t")
    first = registry.open_session("a", registry.challenge("a"), b"t")
    now[0] = 11.0
    with pytest.raises(AccessDenied):
        registry.principal_of(first)
    second = registry.open_session("a", registry.challenge("a"), b"t")
    registry.revoke("a")
    with pytest.raises(AccessDenied):
        registry.principal_of(second)
    with pytest.raises(AccessDenied):
        registry.open_session("a", registry.challenge("a"), b"t")


def session(registry, name):
    registry.enrol(name, "token", name.encode())
    return registry.open_session(name, registry.challenge(name), name.encode())


def test_stored_values_cannot_be_changed_from_outside():
    registry = IdentityRegistry()
    monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))
    a = session(registry, "a")
    value = {"n": [1]}
    record = monitor.write(a, monitor.create_domain(a, "memory", "m"), value)
    value["n"].append(2)
    monitor.read(a, record)["n"].append(3)

    assert monitor.read(a, record) == {"n": [1]}


def test_missing_and_forbidden_records_look_the_same():
    registry = IdentityRegistry()
    monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))
    a, b = session(registry, "a"), session(registry, "b")
    record = monitor.write(a, monitor.create_domain(a, "memory", "m"), 1)
    messages = []
    for target in (record, "no-such-record"):
        with pytest.raises(AccessDenied) as refused:
            monitor.read(b, target)
        messages.append(str(refused.value))

    assert messages[0] == messages[1]


def test_nothing_changes_if_it_cannot_be_logged():
    registry = IdentityRegistry()
    monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))
    a = session(registry, "a")
    domain = monitor.create_domain(a, "memory", "m")

    def fail(kind, data):
        raise OSError("disk full")

    registry.audit.append = fail
    with pytest.raises(OSError):
        monitor.write(a, domain, 1)
    assert not monitor._records


def test_the_gate_does_not_run_an_escalated_action():
    ran = []
    with pytest.raises(CapabilityAccessDenied):
        CapabilityGate().require(SecurityDecision(Decision.ESCALATE, "p", "review"), "t", lambda: ran.append(1))
    assert ran == []


def test_governance_imports_without_torch():
    program = "import sys; sys.modules['torch'] = None; import nsa.governance"
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def kernel():
    registry = IdentityRegistry()
    return registry, ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))


def test_a_retired_name_cannot_be_enrolled_again_to_inherit_its_data():
    registry, monitor = kernel()
    a = session(registry, "a")
    monitor.create_domain(a, "memory", "m")
    registry.revoke("a")

    with pytest.raises(ValueError):
        registry.enrol("a", "token", b"someone-else")


def test_access_cannot_be_granted_ahead_to_a_name_nobody_holds():
    registry, monitor = kernel()
    a = session(registry, "a")
    domain = monitor.create_domain(a, "memory", "m")

    with pytest.raises(AccessDenied):
        monitor.grant(a, domain, "future-principal")


def test_the_owner_of_a_domain_is_told_only_to_those_allowed_in():
    registry, monitor = kernel()
    a, b = session(registry, "a"), session(registry, "b")
    domain = monitor.create_domain(a, "memory", "m")

    assert monitor.owner_of(a, domain) == "a"
    for target in (domain, "no-such-domain"):
        with pytest.raises(AccessDenied):
            monitor.owner_of(b, target)


def test_only_the_registered_function_runs_under_a_tool_name():
    registry, monitor = kernel()
    a = session(registry, "a")
    monitor.register_tool("notify", lambda text: f"sent {text}")
    monitor.allow_tool("a", "notify")

    assert monitor.execute(a, "notify", {"text": "hi"}) == "sent hi"
    with pytest.raises(ValueError):
        monitor.register_tool("notify", lambda: "something else")
    with pytest.raises(AccessDenied):
        monitor.execute(a, "never-registered", {})


def test_a_slow_tool_does_not_block_other_principals():
    import threading

    registry, monitor = kernel()
    a, b = session(registry, "a"), session(registry, "b")
    started, release = threading.Event(), threading.Event()
    monitor.register_tool("slow", lambda: (started.set(), release.wait(5)))
    monitor.allow_tool("a", "slow")
    worker = threading.Thread(target=monitor.execute, args=(a, "slow", {}))
    worker.start()
    assert started.wait(5)
    done = threading.Thread(target=monitor.create_domain, args=(b, "memory", "m"))
    done.start()
    done.join(2)
    blocked = done.is_alive()
    release.set()
    worker.join(5)

    assert not blocked


def test_a_session_token_is_not_printed():
    registry, _ = kernel()
    a = session(registry, "a")

    assert a.token not in repr(a)


def test_known_limit_lineage_follows_a_session_not_a_memory():
    """Carried into a new session by the caller, content loses its origin."""
    registry, monitor = kernel()
    a, b, c = (session(registry, name) for name in "abc")
    hers = monitor.create_domain(a, "memory", "m")
    record = monitor.write(a, hers, "from-a")
    monitor.grant(a, hers, "b")
    carried = monitor.read(b, record)

    again = registry.open_session("b", registry.challenge("b"), b"b")
    his = monitor.create_domain(again, "memory", "m")
    copy = monitor.write(again, his, carried)
    monitor.grant(again, his, "c")

    assert monitor.read(c, copy) == "from-a"
