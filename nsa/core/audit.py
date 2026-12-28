"""Hash-chained, optionally persisted audit log (standard library only).

Each entry's digest covers its content and the previous digest, so editing,
removing or reordering entries is detected. Cutting entries off the end is only
detectable against a ``head`` kept somewhere else.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

GENESIS = "0" * 64


class AuditIntegrityError(RuntimeError):
    """The stored log does not match its own hash chain."""


@dataclass(frozen=True, slots=True)
class AuditEntry:
    sequence: int
    time: float
    kind: str
    data: Mapping[str, Any]
    previous: str
    digest: str


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


def _digest(sequence: int, at: float, kind: str, data: Any, previous: str) -> str:
    return hashlib.sha256(_canonical([sequence, at, kind, data, previous]).encode()).hexdigest()


class AuditLog:
    """Append-only record of security decisions.

    With ``path``, every entry is flushed to disk as one JSON line before
    ``append`` returns, and an existing file is verified when opened. ``append``
    raises if the entry cannot be written, so callers can refuse to act.
    One process should write to a given file.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None, *, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self.head = GENESIS
        self.stamp: dict[str, Any] = {}  # added to every entry appended from now on
        if self.path is not None and self.path.exists():
            self._lines = self.path.read_text(encoding="utf-8").splitlines()
            self.head = self._check(self._lines)

    @staticmethod
    def _parse(line: str) -> AuditEntry:
        return AuditEntry(**json.loads(line))

    @classmethod
    def _check(cls, lines: list[str]) -> str:
        previous = GENESIS
        for number, line in enumerate(lines):
            try:
                e = cls._parse(line)
                valid = (e.sequence == number and e.previous == previous
                         and e.digest == _digest(number, e.time, e.kind, e.data, previous))
            except (ValueError, TypeError) as exc:
                raise AuditIntegrityError(f"audit entry {number} is unreadable") from exc
            if not valid:
                raise AuditIntegrityError(f"audit chain broken at entry {number}")
            previous = e.digest
        return previous

    def append(self, kind: str, data: Mapping[str, Any]) -> AuditEntry:
        with self._lock:
            # Round-trip so that what is hashed is exactly what is stored.
            data = json.loads(_canonical({**data, **self.stamp}))
            sequence, at = len(self._lines), float(self._clock())
            digest = _digest(sequence, at, kind, data, self.head)
            line = _canonical({"sequence": sequence, "time": at, "kind": kind, "data": data,
                               "previous": self.head, "digest": digest})
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            self._lines.append(line)
            self.head = digest
            return self._parse(line)

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        with self._lock:
            return tuple(self._parse(line) for line in self._lines)

    def verify(self, expected_head: str | None = None) -> bool:
        """Recheck the chain, reading the file again when there is one."""
        with self._lock:
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines() if self.path else self._lines
                head = self._check(lines)
            except (AuditIntegrityError, OSError):
                return False
        return expected_head is None or head == expected_head


__all__ = ["AuditEntry", "AuditIntegrityError", "AuditLog", "GENESIS"]
