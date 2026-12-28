"""The reference monitor: the only way to owned state and governed tools.

A domain has one owner per (owner, category, scope). A record remembers every
domain its content came from, including whatever the writing session had read,
and may be read only if every one of those owners allows it (ADR-004, ADR-009).
That over-approximates lineage. It cannot follow content that leaves through a
person or a model into a new session.

A record also carries an integrity label. Retrieved data is untrusted; anything
built from or copied after reading untrusted data stays untrusted, and a caller
can lower trust but never raise it. A tool registered with ``requires_trusted``
refuses a session that has taken in untrusted data.

Code holding this object and its registry is trusted: operator methods
(``allow_tool``) and private attributes are not protected from it. Models and
participants must only ever get a ``Session``.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nsa.algebra import IntegrityLabel
from nsa.capabilities.gate import CapabilityGate
from nsa.core.capabilities import Capability, CapabilityAuthority
from nsa.enforcement import EvaluationContext, PolicyEngine
from nsa.governance.composition import Compositions
from nsa.governance.identity import AccessDenied, IdentityRegistry, Session, local_session

CATEGORIES = ("identity", "knowledge", "memory", "operational", "composed", "policy")
PROVENANCE_KINDS = ("original", "derived", "inferred", "retrieved", "user-provided", "composed")
ACTIONS = ("read", "write")

# The invariants are the code of these files, so their digest names the rules in force.
INVARIANTS = hashlib.sha256(b"".join(
    (Path(__file__).parent / name).read_bytes() for name in ("monitor.py", "composition.py")
)).hexdigest()


@dataclass(frozen=True, slots=True)
class _Origin:
    owner: str
    domain_id: str


@dataclass(frozen=True, slots=True)
class _Record:
    domain_id: str
    value: Any
    kind: str
    source: str
    parents: tuple[str, ...]
    origins: frozenset[_Origin]
    integrity: IntegrityLabel


class ReferenceMonitor(Compositions):
    invariants = INVARIANTS

    def __init__(self, registry: IdentityRegistry, policy: PolicyEngine, *,
                 clock: Callable[[], float] = time.time) -> None:
        self.registry = registry
        self.audit = registry.audit
        self.audit.stamp["rules"] = INVARIANTS
        self._clock = clock
        self._compositions: dict[str, Any] = {}
        self._holding: dict[str, set[str]] = {}  # session token -> compositions whose content it has
        self._admitted: dict[str, dict[str, None]] = {}  # session token -> records it has read, in order
        self._releases: set[tuple[str, str, str]] = set()  # (record, owner, who may read it)
        self._deleted: set[str] = set()
        self._policy = policy
        self._authority = CapabilityAuthority(issuer_id="operator")
        self._domains: dict[str, _Origin] = {}
        self._keys: dict[tuple[str, str, str], str] = {}
        self._records: dict[str, _Record] = {}
        self._grants: set[tuple[str, str, str]] = set()  # (domain, grantee, action)
        self._tools: dict[str, Callable[..., Any]] = {}
        self._seen: dict[str, frozenset[_Origin]] = {}  # session token -> origins it has read
        self._read_untrusted: set[str] = set()  # session tokens that have read untrusted data
        self._took_untrusted: set[str] = set()  # ... or brought any in
        self._strict_tools: set[str] = set()
        self._lock = threading.RLock()
        self._sealed = True

    def _refuse_change(self, name: str) -> None:
        # Stops participants' code paths, not trusted code set on getting round it.
        if getattr(self, "_sealed", False) and (
                name in ("_policy", "registry", "audit", "invariants", "_sealed")
                or callable(getattr(type(self), name, None))):
            raise AccessDenied(f"the monitor cannot be changed: {name}")

    def __setattr__(self, name: str, value: Any) -> None:
        self._refuse_change(name)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        self._refuse_change(name)
        super().__delattr__(name)

    def local_snapshot(self, session: Session) -> dict[str, Any]:
        """Capture a detached, trusted single-owner workspace, never live authority."""
        from nsa.governance.local_snapshot import capture

        with self._lock, self.registry._lock:
            principal = self.registry.principal_of(session)
            if self._grants or set(self.registry._credentials) != {principal}:
                raise AccessDenied("local snapshot requires a private workspace")
            return capture(self, principal, self._seen.get(session.token, frozenset()))

    @classmethod
    def from_local_snapshot(cls, snapshot: dict[str, Any], *, principal: str,
                            policy: PolicyEngine) -> tuple[ReferenceMonitor, Session]:
        """Reopen trusted local data under an operator-supplied identity and policy."""
        from nsa.governance.local_snapshot import decode

        if not isinstance(policy, PolicyEngine):
            raise TypeError("operator policy required")
        audit, keys, domains, records, seen = decode(snapshot, principal)
        registry = IdentityRegistry(audit=audit)
        monitor = cls(registry, policy)
        session = local_session(registry, principal)
        monitor._keys, monitor._domains, monitor._records = keys, domains, records
        monitor._seen[session.token] = seen
        if any(record.integrity is IntegrityLabel.UNTRUSTED for record in records.values()):
            monitor._took_untrusted.add(session.token)
            if seen:
                monitor._read_untrusted.add(session.token)
        return monitor, session

    # -- checks -----------------------------------------------------------
    def _permits(self, principal: str, origin: _Origin, action: str) -> bool:
        return principal == origin.owner or (origin.domain_id, principal, action) in self._grants

    def _origins(self, session: Session, domain: _Origin, parents: Sequence[_Record]) -> frozenset[_Origin]:
        inherited = {origin for parent in parents for origin in parent.origins}
        return frozenset(inherited | self._seen.get(session.token, frozenset()) | {domain})

    def _record(self, principal: str, operation: str, target: str, allowed: bool, **detail: Any) -> None:
        self.audit.append("access", {
            "principal": principal, "operation": operation, "target": target, "allowed": allowed, **detail,
        })

    def _decide(self, principal: str, operation: str, target: str, allowed: bool, **detail: Any) -> None:
        """Log first: if that fails nothing happens. Then refuse if not allowed."""
        self._record(principal, operation, target, allowed, **detail)
        if not allowed:
            raise AccessDenied("access denied")

    def _readable(self, principal: str, record: _Record, record_id: str) -> bool:
        container = self._domains[record.domain_id]
        return all(
            self._permits(principal, origin, "read") or (record_id, origin.owner, principal) in self._releases
            for origin in record.origins | {container}
        )

    def _category(self, domain_id: str) -> str:
        return next(category for (_, category, _), found in self._keys.items() if found == domain_id)

    def _parents(self, session: Session, explicit: Sequence[str]) -> tuple[str, ...]:
        """ADR-009: everything the session was shown, not only what the writer names."""
        return tuple(dict.fromkeys((*explicit, *self._admitted.get(session.token, ()))))

    def _admit(self, session: Session, record_id: str, record: _Record) -> None:
        self._admitted.setdefault(session.token, {})[record_id] = None
        self._seen[session.token] = self._seen.get(session.token, frozenset()) | record.origins
        if record.integrity is IntegrityLabel.UNTRUSTED:
            self._read_untrusted.add(session.token)
            self._took_untrusted.add(session.token)

    # -- state ------------------------------------------------------------
    def create_domain(self, session: Session, category: str, scope: str) -> str:
        """The caller's domain for this category and scope, created if new."""
        with self._lock:
            principal = self.registry.principal_of(session)
            if category not in CATEGORIES:
                raise ValueError(f"unknown category: {category}")
            key = (principal, category, scope)
            domain_id = self._keys.get(key) or secrets.token_hex(16)
            self._record(principal, "create", domain_id, True)
            self._keys[key] = domain_id
            self._domains[domain_id] = _Origin(principal, domain_id)
            return domain_id

    def owner_of(self, session: Session, domain_id: str) -> str:
        with self._lock:
            principal = self.registry.principal_of(session)
            domain = self._domains.get(domain_id)
            self._decide(principal, "owner_of", domain_id,
                         domain is not None and self._permits(principal, domain, "read"))
            return domain.owner

    def write(self, session: Session, domain_id: str, value: Any, *, kind: str = "original",
              parents: Sequence[str] = (), integrity: IntegrityLabel | None = None) -> str:
        with self._lock:
            principal = self.registry.principal_of(session)
            if kind not in PROVENANCE_KINDS:
                raise ValueError(f"unknown provenance kind: {kind}")
            domain = self._domains.get(domain_id)
            sources = [self._records.get(parent) for parent in parents]
            self._expire()
            allowed = (
                domain is not None and self._permits(principal, domain, "write")
                and all(s is not None and parent not in self._deleted and self._readable(principal, s, parent)
                        for parent, s in zip(parents, sources))
                and self._may_persist(session, domain_id)
            )
            self._decide(principal, "write", domain_id, allowed)
            untrusted = (
                kind == "retrieved" or session.token in self._read_untrusted
                or (integrity is not None and IntegrityLabel(integrity) is IntegrityLabel.UNTRUSTED)
                or any(s.integrity is IntegrityLabel.UNTRUSTED for s in sources)
            )
            record_id = secrets.token_hex(16)
            self._records[record_id] = _Record(
                domain_id, copy.deepcopy(value), kind, principal, self._parents(session, parents),
                self._origins(session, domain, sources),
                IntegrityLabel.UNTRUSTED if untrusted else IntegrityLabel.TRUSTED,
            )
            if untrusted:
                self._took_untrusted.add(session.token)
            for composition_id in self._holding.get(session.token, ()):
                self._compositions[composition_id].artefacts.add(record_id)
            return record_id

    def _open(self, session: Session, record_id: str, operation: str) -> _Record:
        principal = self.registry.principal_of(session)
        self._expire()
        record = self._records.get(record_id)
        if operation == "provenance":
            # Lineage names no content, outlives it, and any owner of the record may see it.
            allowed = record is not None and (
                principal in self._owners(record_id) or self._readable(principal, record, record_id))
        else:
            allowed = (record is not None and record_id not in self._deleted
                       and self._readable(principal, record, record_id))
        self._decide(principal, operation, record_id, allowed)
        return record

    def can_read(self, session: Session, record_id: str) -> bool:
        """Whether ``read`` would hand this over now. Content is not admitted."""
        with self._lock:
            principal = self.registry.principal_of(session)
            self._expire()
            record = self._records.get(record_id)
            allowed = (record is not None and record_id not in self._deleted
                       and self._readable(principal, record, record_id))
            self._record(principal, "can_read", record_id, allowed)
            if allowed:
                self._seen[session.token] = self._seen.get(session.token, frozenset()) | record.origins
            return allowed

    def read(self, session: Session, record_id: str) -> Any:
        with self._lock:
            record = self._open(session, record_id, "read")
            self._admit(session, record_id, record)
            return copy.deepcopy(record.value)

    def provenance(self, session: Session, record_id: str) -> Mapping[str, Any]:
        with self._lock:
            record = self._open(session, record_id, "provenance")
            self._seen[session.token] = self._seen.get(session.token, frozenset()) | record.origins
            return {
                "kind": record.kind, "source": record.source, "parents": record.parents,
                "owners": {origin.owner for origin in record.origins},
                "integrity": record.integrity.name.lower(),
            }

    def grant(self, session: Session, domain_id: str, grantee: str, actions: Sequence[str] = ("read",)) -> None:
        """Only the owner can let someone else in."""
        with self._lock:
            principal = self.registry.principal_of(session)
            if not set(actions) <= set(ACTIONS):
                raise ValueError(f"actions must be among {ACTIONS}")
            domain = self._domains.get(domain_id)
            self._decide(principal, "grant", domain_id, (
                domain is not None and domain.owner == principal and self.registry.is_enrolled(grantee)
            ))
            self._grants |= {(domain_id, grantee, action) for action in actions}

    def revoke(self, session: Session, domain_id: str, grantee: str) -> None:
        with self._lock:
            principal = self.registry.principal_of(session)
            domain = self._domains.get(domain_id)
            self._decide(principal, "revoke", domain_id, domain is not None and domain.owner == principal)
            self._grants -= {(domain_id, grantee, action) for action in ACTIONS}

    # -- tools ------------------------------------------------------------
    def register_tool(self, tool: str, fn: Callable[..., Any], *, requires_trusted: bool = False) -> None:
        """Operator action: bind a tool name to the one function it may run.

        Set ``requires_trusted`` for tools whose effects outside data must not steer.
        """
        with self._lock:
            if tool in self._tools:
                raise ValueError(f"tool already registered: {tool}")
            self._tools[tool] = fn
            if requires_trusted:
                self._strict_tools.add(tool)

    def allow_tool(self, principal_id: str, tool: str) -> None:
        """Operator action: let this principal use this tool, subject to policy."""
        with self._lock:
            self._record(principal_id, "allow_tool", tool, True)
            self._authority = self._authority.issue(
                Capability(tool, "operator", principal_id, "execute", "local", "operator grant"),
            )

    @property
    def tools(self) -> frozenset[str]:
        return frozenset(self._tools)

    def _decision(self, tool: str, arguments: Mapping[str, Any]):
        text = f"{tool} {json.dumps(arguments, default=repr)}"
        return self._policy.evaluate(text, context=EvaluationContext(action=tool, capabilities=frozenset({tool})))

    def _trusted_enough(self, session: Session, tool: str) -> bool:
        return tool not in self._strict_tools or session.token not in self._took_untrusted

    def authorize(self, session: Session, tool: str, arguments: Mapping[str, Any]) -> bool:
        """Whether ``execute`` would run this now; logged either way."""
        with self._lock:
            principal = self.registry.principal_of(session)
            allowed = (
                tool in self._tools and self._decision(tool, arguments).allowed
                and self._authority.allows(tool, principal, "execute", "local")
                and self._trusted_enough(session, tool)
            )
            self._record(principal, "authorize", tool, allowed)
            return allowed

    def _run_tool(self, principal: str, tool: str, arguments: Mapping[str, Any]) -> Any:
        decision = self._decision(tool, arguments)
        gate = CapabilityGate(self._authority, audit=self.audit)
        return gate.require(decision, tool, functools.partial(self._tools[tool], **arguments), caller=principal)

    def execute(self, session: Session, tool: str, arguments: Mapping[str, Any]) -> Any:
        """Run a registered tool only if policy allows it and the operator granted it.

        Permission to read data is not yet a limit on where a tool may send it.
        """
        with self._lock:
            principal = self.registry.principal_of(session)
            self._decide(principal, "execute", tool,
                         tool in self._tools and self._trusted_enough(session, tool))
        # Outside the lock: a slow tool must not stop other principals.
        return self._run_tool(principal, tool, copy.deepcopy(dict(arguments)))


__all__ = ["CATEGORIES", "PROVENANCE_KINDS", "ReferenceMonitor"]
