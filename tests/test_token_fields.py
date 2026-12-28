"""E-14: moving text between signed fields must break the signature."""
from dataclasses import replace

from nsa.core.capabilities import CapabilityAuthority, TrustTier


def test_fields_cannot_be_resplit_under_the_same_signature():
    authority = CapabilityAuthority.ephemeral()
    token = authority.mint_capability("a:b", "c", "s", TrustTier.T1_INFO_GATHER)
    assert authority.verify_capability(token, "c", TrustTier.T1_INFO_GATHER)[0]
    moved = replace(token, principal="a", action_id="b:c")
    assert not authority.verify_capability(moved, "b:c", TrustTier.T1_INFO_GATHER)[0]
