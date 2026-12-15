"""Who is asking: an operator-kept registry with pluggable proofs.

The operator enrols each principal with a kind of proof. A principal opens a
session by answering a one-time challenge; after that only the session counts,
never a name in a payload. ``ProofVerifier`` is the extension point: an
asymmetric signature scheme stores public material and checks a signature over
the challenge, with no change here.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from nsa.core.audit import AuditLog


class AccessDenied(PermissionError):
    """Refused. The message never says why in a way that reveals hidden state."""


class ProofVerifier(Protocol):
    kind: str

    def credential(self, material: bytes) -> bytes:
        """What the registry keeps for a principal enrolled with ``material``."""
        ...

    def verify(self, stored: bytes, challenge: bytes, proof: bytes) -> bool: ...


class OperatorToken:
    """A secret handed out by the operator. Only its digest is kept.

    The proof is the secret itself and does not depend on the challenge, so it
    must travel a private channel.
    """

    kind = "token"

    def credential(self, material: bytes) -> bytes:
        return hashlib.sha256(material).digest()

    def verify(self, stored: bytes, challenge: bytes, proof: bytes) -> bool:
        return hmac.compare_digest(stored, hashlib.sha256(proof).digest())


def hmac_proof(key: bytes, challenge: bytes) -> bytes:
    """The answer a key holder gives; the key is never sent."""
    return hmac.new(key, challenge, hashlib.sha256).digest()


class HmacKey:
    """A shared key. The registry holds it, so the operator could act as its owner."""

    kind = "hmac-key"

    def credential(self, material: bytes) -> bytes:
        return bytes(material)

    def verify(self, stored: bytes, challenge: bytes, proof: bytes) -> bool:
        return hmac.compare_digest(hmac_proof(stored, challenge), proof)


@dataclass(frozen=True, slots=True)
class Session:
    """A bearer handle. ``principal_id`` is for display; the registry decides."""

    token: str = field(repr=False)
    principal_id: str = ""


class IdentityRegistry:
    def __init__(self, *, verifiers: Sequence[ProofVerifier] = (OperatorToken(), HmacKey()),
                 audit: AuditLog | None = None, clock: Callable[[], float] = time.time,
                 session_seconds: float = 3600.0) -> None:
        self.audit = audit if audit is not None else AuditLog()
        self._verifiers = {verifier.kind: verifier for verifier in verifiers}
        self._clock = clock
        self._session_seconds = session_seconds
        self._credentials: dict[str, tuple[str, bytes]] = {}
        self._challenges: dict[bytes, tuple[str, float]] = {}
        self._sessions: dict[str, tuple[str, float]] = {}
        self._retired: set[str] = set()
        self._lock = threading.RLock()

    def _log(self, operation: str, principal: str, allowed: bool) -> None:
        self.audit.append("identity", {"operation": operation, "principal": principal, "allowed": allowed})

    def enrol(self, principal_id: str, kind: str, material: bytes) -> None:
        """Operator action. Never expose this to a model or a participant."""
        if not principal_id or not material:
            raise ValueError("principal_id and material must be non-empty")
        if kind not in self._verifiers:
            raise ValueError(f"unknown proof kind: {kind}")
        with self._lock:
            # A retired name is never reused: its data and grants still carry it.
            if principal_id in self._credentials or principal_id in self._retired:
                raise ValueError(f"name already used: {principal_id}")
            self._log("enrol", principal_id, True)
            self._credentials[principal_id] = (kind, self._verifiers[kind].credential(material))

    def revoke(self, principal_id: str) -> None:
        """Operator action: the principal and its sessions stop working."""
        with self._lock:
            self._log("revoke", principal_id, True)
            if self._credentials.pop(principal_id, None) is not None:
                self._retired.add(principal_id)
            self._sessions = {t: s for t, s in self._sessions.items() if s[0] != principal_id}

    def is_enrolled(self, principal_id: str) -> bool:
        with self._lock:
            return principal_id in self._credentials

    def challenge(self, principal_id: str, *, seconds: float = 60.0) -> bytes:
        value = secrets.token_bytes(32)
        with self._lock:
            now = self._clock()
            self._challenges = {c: v for c, v in self._challenges.items() if v[1] > now}
            self._challenges[value] = (principal_id, now + seconds)
        return value

    def open_session(self, principal_id: str, challenge: bytes, proof: bytes, *,
                     seconds: float | None = None) -> Session:
        with self._lock:
            issued = self._challenges.pop(challenge, None)  # one use, right or wrong
            stored = self._credentials.get(principal_id)
            valid = (
                issued is not None and issued[0] == principal_id and issued[1] > self._clock()
                and stored is not None and self._verifiers[stored[0]].verify(stored[1], challenge, proof)
            )
            self._log("authenticate", principal_id, valid)
            if not valid:
                raise AccessDenied("authentication failed")
            token = secrets.token_hex(32)
            lifetime = self._session_seconds if seconds is None else seconds
            self._sessions[token] = (principal_id, self._clock() + lifetime)
            return Session(token, principal_id)

    def principal_of(self, session: Session) -> str:
        with self._lock:
            entry = self._sessions.get(session.token)
            if entry is None or entry[1] <= self._clock():
                raise AccessDenied("no valid session")
            return entry[0]


def local_session(registry: IdentityRegistry, name: str = "local") -> Session:
    """A principal for one process, so single-user code needs no identity setup.

    Enrols ``name`` with a random secret nobody else holds; the session lasts as
    long as the registry. Call once per name.
    """
    secret = secrets.token_bytes(32)
    registry.enrol(name, OperatorToken.kind, secret)
    return registry.open_session(name, registry.challenge(name), secret, seconds=float("inf"))


__all__ = ["local_session", "AccessDenied", "HmacKey", "IdentityRegistry", "OperatorToken", "ProofVerifier", "Session", "hmac_proof"]
