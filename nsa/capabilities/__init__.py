"""NSA capability-based access control and enforcement gates."""
from nsa.capabilities.gate import (
    CapabilityAccessDenied,
    CapabilityApprovalRequired,
    CapabilityAuditRecord,
    CapabilityGate,
    grant_approval,
)
from nsa.capabilities.model import Capability, CapabilityAuthority

__all__ = [
    "Capability",
    "CapabilityAuthority",
    "CapabilityAccessDenied",
    "CapabilityApprovalRequired",
    "CapabilityAuditRecord",
    "CapabilityGate",
    "grant_approval",
]
