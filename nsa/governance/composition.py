"""Temporary sharing between owners, and what survives it (ADR-004, 006, 009).

A composition is not an identity and holds no authority. It states a purpose, a
limit and a lifetime. Each owner offers single records to it; a record is handed
over only if every other owner of it offered it. Writing into memory or knowledge
is refused to a session that has taken in another owner's content this way,
except by ``promote``, which needs those owners' approval. When a composition
ends, what was written while holding its content is reduced to a tombstone:
lineage stays, content goes.

The limit counts distinct records handed to a participant. The monitor cannot
judge whether a record serves the stated purpose, or what a reader does with it.
"""
from __future__ import annotations

import copy
import math
import secrets
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from nsa.algebra import IntegrityLabel
from nsa.governance.identity import Session

_PERSISTENT = ("identity", "knowledge", "memory", "policy")


@dataclass
class _Composition:
    id: str
    participants: frozenset[str]
    purpose: str
    limit: int
    expires_at: float
    joined: set = field(default_factory=set)
    consents: set = field(default_factory=set)    # (record, owner who agreed to hand it over)
    approvals: set = field(default_factory=set)   # (record, owner, who may keep it)
    disclosed: dict = field(default_factory=dict)  # principal -> records handed over
    artefacts: set = field(default_factory=set)   # written while holding shared content
    closed: str = ""


class Compositions:
    """Mixed into ReferenceMonitor, which owns the lock, records and audit log."""

    # -- lifecycle --------------------------------------------------------
    def compose(self, session: Session, participants: Sequence[str], *, purpose: str,
                limit: int, seconds: float) -> str:
        with self._lock:
            principal = self.registry.principal_of(session)
            if not purpose.strip() or type(limit) is not int or limit < 1 or not 0 < seconds < math.inf:
                raise ValueError("a composition needs a purpose, a positive limit and a finite lifetime")
            members = frozenset(participants)
            composition_id = secrets.token_hex(16)
            self._decide(principal, "compose", composition_id, (
                principal in members and len(members) > 1
                and all(self.registry.is_enrolled(m) for m in members)
            ), purpose=purpose, participants=sorted(members), limit=limit)
            self._compositions[composition_id] = _Composition(
                composition_id, members, purpose, limit, self._clock() + seconds)
            return composition_id

    def _expire(self) -> None:
        """End compositions that ran out of time or lost a participant."""
        for composition in self._compositions.values():
            if not composition.closed:
                if composition.expires_at <= self._clock():
                    self._close(composition, "expired")
                elif not all(self.registry.is_enrolled(m) for m in composition.participants):
                    self._close(composition, "participant removed")

    def _close(self, composition: _Composition, reason: str) -> None:
        self._record("monitor", "composition_end", composition.id, True, reason=reason)
        composition.closed = reason
        self._reconcile(composition)

    def _reconcile(self, composition: _Composition) -> None:
        for record_id in composition.artefacts:
            self._tombstone(record_id)
        composition.consents.clear()
        composition.approvals.clear()
        composition.disclosed.clear()

    def _open_composition(self, session: Session, composition_id: str, operation: str,
                          *, joined: bool = True) -> tuple[str, _Composition]:
        principal = self.registry.principal_of(session)
        self._expire()
        composition = self._compositions.get(composition_id)
        if composition is None or composition.closed or principal not in (
                composition.joined if joined else composition.participants):
            self._decide(principal, operation, composition_id, False)
        return principal, composition

    def join(self, session: Session, composition_id: str) -> None:
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "join", joined=False)
            self._record(principal, "join", composition_id, True)
            composition.joined.add(principal)

    def terminate(self, session: Session, composition_id: str) -> None:
        """Any participant can end it for everyone."""
        with self._lock:
            _, composition = self._open_composition(session, composition_id, "terminate", joined=False)
            self._close(composition, "terminated")

    # -- exchange ---------------------------------------------------------
    def _owners(self, record_id: str) -> frozenset[str]:
        record = self._records[record_id]
        return frozenset(o.owner for o in record.origins | {self._domains[record.domain_id]})

    def _owned(self, principal: str, record_id: str) -> bool:
        return record_id in self._records and record_id not in self._deleted and principal in self._owners(record_id)

    def offer(self, session: Session, composition_id: str, record_id: str) -> None:
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "offer")
            self._decide(principal, "offer", record_id, self._owned(principal, record_id))
            composition.consents.add((record_id, principal))

    def withdraw(self, session: Session, composition_id: str, record_id: str) -> None:
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "withdraw")
            self._record(principal, "withdraw", record_id, True)
            composition.consents.discard((record_id, principal))
            composition.approvals -= {a for a in composition.approvals if a[:2] == (record_id, principal)}

    def _shared_allows(self, composition: _Composition, principal: str, record_id: str) -> bool:
        others = self._owners(record_id) - {principal}
        if not others:
            return True
        handed = composition.disclosed.get(principal, set())
        return (all((record_id, owner) in composition.consents for owner in others)
                and (record_id in handed or len(handed) < composition.limit))

    def read_shared(self, session: Session, composition_id: str, record_id: str) -> Any:
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "composition_read")
            record = self._records.get(record_id)
            self._decide(principal, "composition_read", record_id, (
                record is not None and record_id not in self._deleted
                and self._shared_allows(composition, principal, record_id)
            ), composition=composition_id)
            if self._owners(record_id) - {principal}:
                composition.disclosed.setdefault(principal, set()).add(record_id)
                self._holding.setdefault(session.token, set()).add(composition_id)
            self._admit(session, record_id, record)
            return copy.deepcopy(record.value)

    def contribute(self, session: Session, composition_id: str, value: Any) -> str:
        """Write into the shared working space. It belongs to everyone it came from."""
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "contribute")
            domain = self.create_domain(session, "composed", composition_id)
            record_id = self.write(session, domain, value, kind="composed")
            composition.artefacts.add(record_id)
            composition.consents.add((record_id, principal))
            return record_id

    # -- what survives ----------------------------------------------------
    def approve_promotion(self, session: Session, composition_id: str, record_id: str, grantee: str) -> None:
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "approve_promotion")
            self._decide(principal, "approve_promotion", record_id, (
                self._owned(principal, record_id) and grantee in composition.participants
            ), grantee=grantee)
            composition.approvals.add((record_id, principal, grantee))

    def promote(self, session: Session, composition_id: str, record_id: str, domain_id: str) -> str:
        """Keep a copy in the caller's memory or knowledge, with every other owner's approval."""
        with self._lock:
            principal, composition = self._open_composition(session, composition_id, "promote")
            record, domain = self._records.get(record_id), self._domains.get(domain_id)
            others = self._owners(record_id) - {principal} if record is not None else frozenset()
            self._decide(principal, "promote", record_id, (
                record is not None and record_id not in self._deleted
                and domain is not None and domain.owner == principal
                and self._category(domain_id) in ("memory", "knowledge")
                and all((record_id, owner, principal) in composition.approvals for owner in others)
            ), domain=domain_id)
            copy_id = secrets.token_hex(16)
            self._records[copy_id] = replace(
                record, domain_id=domain_id, value=copy.deepcopy(record.value), source=principal,
                parents=(record_id,), origins=record.origins | {domain},
            )
            self._releases |= {(copy_id, owner, principal) for owner in others}
            if record.integrity is IntegrityLabel.UNTRUSTED:
                self._took_untrusted.add(session.token)
            return copy_id

    def revoke_release(self, session: Session, record_id: str, grantee: str) -> None:
        """An owner takes back a promoted copy."""
        with self._lock:
            principal = self.registry.principal_of(session)
            self._decide(principal, "revoke_release", record_id,
                         (record_id, principal, grantee) in self._releases, grantee=grantee)
            self._releases.discard((record_id, principal, grantee))

    def _tombstone(self, record_id: str) -> None:
        self._records[record_id] = replace(self._records[record_id], value=None)
        self._deleted.add(record_id)

    def delete(self, session: Session, record_id: str) -> None:
        """The domain owner erases the content; lineage stays (ADR-009)."""
        with self._lock:
            principal = self.registry.principal_of(session)
            record = self._records.get(record_id)
            self._decide(principal, "delete", record_id,
                         record is not None and self._domains[record.domain_id].owner == principal)
            self._tombstone(record_id)

    def ancestors(self, session: Session, record_id: str) -> frozenset[str]:
        with self._lock:
            found: set[str] = set()
            pending = list(self.provenance(session, record_id)["parents"])
            while pending:
                parent = pending.pop()
                if parent not in found:
                    found.add(parent)
                    pending.extend(self._records[parent].parents)
            return frozenset(found)

    # -- what writing may do ----------------------------------------------
    def _may_persist(self, session: Session, domain_id: str) -> bool:
        holding = self._holding.get(session.token)
        if not holding:
            return True
        if any(self._compositions[c].closed for c in holding):
            return False  # the session still holds content it was to give up
        return self._category(domain_id) not in _PERSISTENT
