"""Strict Capability Enforcement Gate for NSA."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from nsa.core.capabilities import CapabilityAuthority, CapabilityToken, TrustTier
from nsa.core.audit import AuditLog
from nsa.decision import Decision, SecurityDecision


class CapabilityAccessDenied(PermissionError):
    """Raised when an action or capability invocation is denied by policy or missing authority."""
    pass


class CapabilityApprovalRequired(PermissionError):
    """Raised when an action requires human or external out-of-band approval before execution."""
    pass


_APPROVAL_TIER = TrustTier.T3_SIDE_EFFECTS


def _check_plain(value: Any) -> None:
    """Only values with one unambiguous JSON form can be approved."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) in (list, tuple):
        for item in value:
            _check_plain(item)
    elif type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _check_plain(item)
    else:
        raise ValueError(f"an argument of type {type(value).__name__} cannot be approved")


def _call_digest(caller: str, capability_name: str, args: Sequence[Any], kwargs: Dict[str, Any]) -> str:
    call = [caller, capability_name, list(args), kwargs]
    _check_plain(call)
    return hashlib.sha256(json.dumps(call, sort_keys=True).encode("utf-8")).hexdigest()


def grant_approval(
    approver: CapabilityAuthority,
    capability_name: str,
    args: Sequence[Any] = (),
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    caller: str = "agent_system",
    validity_sec: float = 60.0,
) -> CapabilityToken:
    """Approve one call, with these exact arguments, by this caller.

    Only whoever holds ``approver`` can do this; keep it away from the model and
    its tools.
    """
    return approver.mint_capability(
        caller, f"approve:{capability_name}", _call_digest(caller, capability_name, args, kwargs or {}),
        _APPROVAL_TIER, validity_sec,
    )


@dataclass(frozen=True)
class CapabilityAuditRecord:
    """Immutable audit entry generated for every gated invocation attempt."""

    record_id: str
    timestamp_utc: float
    capability_name: str
    decision: str
    policy: str
    reason: str
    permitted: bool
    caller: str
    args_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CapabilityGate:
    """Mediation reference monitor between SecurityDecision and actual tool/capability execution."""

    def __init__(self, authority: Optional[CapabilityAuthority] = None, strict_approval: bool = True,
                 audit: Optional[AuditLog] = None, approver: Optional[CapabilityAuthority] = None) -> None:
        self.authority = authority
        self.approver = approver
        self.audit = audit if audit is not None else AuditLog()
        self.strict_approval = strict_approval
        self._audit_log: List[CapabilityAuditRecord] = []
        self._invocation_count: int = 0
        self._denial_count: int = 0

    @property
    def audit_log(self) -> Sequence[CapabilityAuditRecord]:
        return tuple(self._audit_log)

    @property
    def total_invocations(self) -> int:
        return self._invocation_count

    @property
    def total_denials(self) -> int:
        return self._denial_count

    def _record_audit(
        self,
        capability_name: str,
        decision: SecurityDecision,
        permitted: bool,
        caller: str,
        args_digest: str,
    ) -> CapabilityAuditRecord:
        ts = time.time()
        raw = f"{ts:.6f}:{capability_name}:{decision.decision.value}:{permitted}:{caller}:{args_digest}"
        rid = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        rec = CapabilityAuditRecord(
            record_id=rid,
            timestamp_utc=ts,
            capability_name=capability_name,
            decision=decision.decision.value,
            policy=decision.policy,
            reason=decision.reason,
            permitted=permitted,
            caller=caller,
            args_digest=args_digest,
        )
        self.audit.append("capability", rec.to_dict())
        self._audit_log.append(rec)
        return rec

    def require(
        self,
        decision: SecurityDecision,
        capability_name: str,
        fn: Callable[..., Any],
        *args: Any,
        caller: str = "agent_system",
        approval_token: Optional[CapabilityToken] = None,
        capability_scope: str = "local",
        **kwargs: Any,
    ) -> Any:
        """Execute fn if and only if decision allows and capability requirements are satisfied.
        
        Guarantees:
        1. If decision is DENY -> fn is NEVER invoked (invocation count unchanged), CapabilityAccessDenied is raised.
        2. If decision is REQUIRE_APPROVAL, fn runs only with an unused, unexpired token from
           ``grant_approval`` for this caller, capability and arguments, signed by ``approver``.
           Otherwise CapabilityApprovalRequired is raised.
        3. If decision is ALLOW -> fn is executed and result returned.
        """
        args_repr = f"args={len(args)}:kwargs={sorted(kwargs.keys())}"
        args_digest = hashlib.sha256(args_repr.encode("utf-8")).hexdigest()[:8]

        # 1. Check DENY, REDACT or ESCALATE: an action awaiting review does not run
        if decision.decision in {Decision.DENY, Decision.REDACT, Decision.ESCALATE}:
            self._denial_count += 1
            self._record_audit(capability_name, decision, permitted=False, caller=caller, args_digest=args_digest)
            raise CapabilityAccessDenied(
                f"Capability '{capability_name}' access DENIED by policy '{decision.policy}': {decision.reason}"
            )

        # 2. Check Authority if registered
        if self.authority is not None:
            # Check if capability is authorized
            has_cap = self.authority.allows(capability_name, subject=caller, action="execute", scope=capability_scope)
            if not has_cap:
                self._denial_count += 1
                self._record_audit(capability_name, decision, permitted=False, caller=caller, args_digest=args_digest)
                raise CapabilityAccessDenied(
                    f"CapabilityAuthority does not authorize subject '{caller}' for '{capability_name}'"
                )

        # 3. Check approval last, so a call refused above does not use it up
        if decision.decision == Decision.REQUIRE_APPROVAL and self.strict_approval:
            try:
                _check_plain([args, kwargs])
                # Copies, so the arguments cannot change between approval check and call
                args, kwargs = copy.deepcopy((args, kwargs))
                problem = self._approval_problem(approval_token, caller, capability_name, args, kwargs)
            except (ValueError, RecursionError) as error:
                problem = str(error)
            if problem:
                self._denial_count += 1
                self._record_audit(capability_name, decision, permitted=False, caller=caller, args_digest=args_digest)
                raise CapabilityApprovalRequired(
                    f"Capability '{capability_name}' REQUIRES APPROVAL under policy '{decision.policy}': "
                    f"{decision.reason} ({problem})"
                )

        # 4. Permitted execution
        self._invocation_count += 1
        self._record_audit(capability_name, decision, permitted=True, caller=caller, args_digest=args_digest)
        return fn(*args, **kwargs)

    def _approval_problem(
        self, token: Any, caller: str, capability_name: str,
        args: Sequence[Any], kwargs: Dict[str, Any],
    ) -> str:
        """Why the token does not approve this call, or "" after using it up."""
        if self.approver is None:
            return "no approver is configured"
        if not isinstance(token, CapabilityToken):
            return "no approval token"
        action = f"approve:{capability_name}"
        digest = _call_digest(caller, capability_name, args, kwargs)
        # Exact matches: verification alone would accept a wildcard action.
        if (token.principal, token.action_id, token.scope) != (caller, action, digest):
            return "approval is for a different call"
        ok, reason = self.approver.verify_and_consume_capability(token, action, _APPROVAL_TIER)
        return "" if ok else reason


__all__ = [
    "CapabilityAccessDenied",
    "CapabilityApprovalRequired",
    "CapabilityAuditRecord",
    "CapabilityGate",
    "grant_approval",
]
