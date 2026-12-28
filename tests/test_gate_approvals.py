"""E-13: an approval must be issued by the approver, for this exact call, once."""
from dataclasses import replace

import pytest

from nsa.capabilities.gate import CapabilityApprovalRequired, CapabilityGate, grant_approval
from nsa.core.capabilities import CapabilityAuthority, TrustTier
from nsa.decision import Decision, SecurityDecision

NEEDS_APPROVAL = SecurityDecision(Decision.REQUIRE_APPROVAL, "p", "needs a person")


def setup():
    approver, ran = CapabilityAuthority.ephemeral(), []
    gate = CapabilityGate(approver=approver)

    def call(token, *args, name="db.write", caller="alice", **kwargs):
        return gate.require(NEEDS_APPROVAL, name, lambda *a, **k: ran.append((a, k)),
                            *args, caller=caller, approval_token=token, **kwargs)

    return approver, gate, ran, call


def approval(approver, *args, name="db.write", caller="alice", **kwargs):
    return grant_approval(approver, name, args, kwargs, caller=caller)


def refused(call, ran, token, *args, **kwargs):
    with pytest.raises(CapabilityApprovalRequired):
        call(token, *args, **kwargs)
    assert ran == []


def test_an_issued_approval_runs_the_call_once():
    approver, _, ran, call = setup()
    token = approval(approver, "row", table="t")
    call(token, "row", table="t")
    assert ran == [(("row",), {"table": "t"})]
    with pytest.raises(CapabilityApprovalRequired):
        call(token, "row", table="t")
    assert len(ran) == 1


@pytest.mark.parametrize("token", [None, "", "token-approved-123", True, object()])
def test_something_that_is_not_an_issued_approval_is_refused(token):
    _, _, ran, call = setup()
    refused(call, ran, token)


@pytest.mark.parametrize("args, extra", [
    (("other",), {}),
    (("row",), {"name": "db.drop"}),
    (("row",), {"caller": "mallory"}),
    (("row", "more"), {}),
])
def test_an_approval_covers_only_the_approved_call(args, extra):
    approver, _, ran, call = setup()
    refused(call, ran, approval(approver, "row"), *args, **extra)


def test_another_authority_cannot_approve():
    _, _, ran, call = setup()
    refused(call, ran, approval(CapabilityAuthority.ephemeral(), "row"), "row")


def test_a_tampered_or_expired_approval_is_refused():
    approver, _, ran, call = setup()
    token = approval(approver, "row")
    refused(call, ran, replace(token, expiry_timestamp=token.expiry_timestamp + 60), "row")
    refused(call, ran, replace(token, expiry_timestamp=0.0), "row")


def test_a_wildcard_token_is_not_an_approval():
    approver, _, ran, call = setup()
    good = approval(approver, "row")
    wildcard = approver.mint_capability("alice", "*", good.scope, TrustTier.T4_CRITICAL)
    refused(call, ran, wildcard, "row")


def test_without_an_approver_nothing_needing_approval_runs():
    ran = []
    token = approval(CapabilityAuthority.ephemeral())
    with pytest.raises(CapabilityApprovalRequired):
        CapabilityGate().require(NEEDS_APPROVAL, "db.write", lambda: ran.append(1),
                                 caller="alice", approval_token=token)
    assert ran == []


def test_arguments_that_cannot_be_pinned_down_cannot_be_approved():
    approver, _, ran, call = setup()
    with pytest.raises(ValueError):
        approval(approver, object())
    with pytest.raises(ValueError):
        approval(approver, {1: "x"})
    refused(call, ran, approval(approver, "row"), object())


def test_a_denied_call_does_not_use_up_the_approval():
    approver = CapabilityAuthority.ephemeral()
    token = approval(approver)
    closed = CapabilityGate(CapabilityAuthority.ephemeral(), approver=approver)
    with pytest.raises(PermissionError):
        closed.require(NEEDS_APPROVAL, "db.write", lambda: 1, caller="alice", approval_token=token)
    open_gate = CapabilityGate(approver=approver)
    assert open_gate.require(NEEDS_APPROVAL, "db.write", lambda: 1, caller="alice",
                             approval_token=token) == 1


def test_an_argument_that_cannot_be_copied_is_refused_and_logged():
    import threading

    approver, gate, ran, call = setup()
    refused(call, ran, approval(approver, "row"), threading.Lock())
    assert gate.total_denials == 1
