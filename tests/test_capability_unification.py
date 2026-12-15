"""K1: one capability authority for standing grants and signed tokens (audit A-02, E-11)."""
import warnings

import pytest

from nsa.capabilities import Capability, CapabilityAuthority
from nsa.core.capabilities import CapabilityAuthority as CoreAuthority
from nsa.core.capabilities import TrustTier


def grant(**overrides):
    values = dict(capability_id="c", issuer="root", subject="agent", action="execute",
                  scope="local", purpose="test")
    values.update(overrides)
    return Capability(**values)


def test_there_is_one_authority_class_for_both_kinds_of_authority():
    assert CapabilityAuthority is CoreAuthority
    authority = CapabilityAuthority(issuer_id="root").issue(grant())
    token = authority.mint_capability("agent", "c", "local", TrustTier.T2_REVERSIBLE)

    assert authority.allows("c", "agent", "execute", "local")
    assert authority.verify_capability(token, "c", TrustTier.T2_REVERSIBLE)[0]


def test_issuing_does_not_widen_the_original_and_replay_state_is_shared():
    before = CapabilityAuthority(issuer_id="root")
    after = before.issue(grant())
    token = before.mint_capability("agent", "c", "local", TrustTier.T2_REVERSIBLE)

    assert not before.allows("c", "agent", "execute", "local")
    assert after.consume_capability(token)[0]
    assert not before.verify_capability(token, "c", TrustTier.T2_REVERSIBLE)[0]


def test_grants_from_another_issuer_are_refused():
    with pytest.raises(PermissionError):
        CapabilityAuthority(issuer_id="root", capabilities=(grant(issuer="model"),))
    with pytest.raises(PermissionError):
        CapabilityAuthority(issuer_id="root").issue(grant(issuer="model"))


def test_default_secret_is_random_and_an_issuer_cannot_be_passed_as_the_key():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first, second = CapabilityAuthority(), CapabilityAuthority()
    token = first.mint_capability("p", "a", "s", TrustTier.T2_REVERSIBLE)

    assert not second.verify_capability(token, "a", TrustTier.T2_REVERSIBLE)[0]
    assert not hasattr(CapabilityAuthority, "DEMO_SECRET")
    with pytest.raises(TypeError, match="issuer_id"):
        CapabilityAuthority("root")
