"""Local provider journal for a trusted single writer and one effect per intake."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

from nsa.cce.effects import EffectReceipt, TwoPhaseEffect, TwoPhaseExecutor
from nsa.cce.intake import _canonical_json, _hash_record, _json_value

Outcome = Literal["applied", "not_applied", "unknown"]


class EffectUncertain(RuntimeError):
    """Do not finalize intake or replay the transaction automatically."""


class RecoverableEffectExecutor(TwoPhaseExecutor):
    """Bind a synchronous two-phase provider to a stable idempotency key.

    The provider must deduplicate commits by key. Preparation is reversible
    and must not apply the action. Lookup must independently verify the key;
    not_applied means no outstanding request can subsequently take effect.
    Serialize execution and recovery, and retain the database across restarts.
    """

    def __init__(self, path: str | Path, provider: Callable[[str], TwoPhaseEffect],
                 lookup: Callable[[str], Outcome]) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.lookup = lookup
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("""CREATE TABLE IF NOT EXISTS effects (
                sequence INTEGER PRIMARY KEY, effect_id TEXT NOT NULL,
                intake_id TEXT NOT NULL, request TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT)""")
            database.execute("CREATE INDEX IF NOT EXISTS by_effect ON effects(effect_id, sequence)")

    @staticmethod
    def key(intake_id: str) -> str:
        if not isinstance(intake_id, str) or not intake_id.strip():
            raise ValueError("durable effect requires an intake id")
        return _hash_record({"schema": "nsa.effect.v1", "intake_id": intake_id})

    def _latest(self, key):
        with closing(sqlite3.connect(self.path)) as database:
            database.row_factory = sqlite3.Row
            return database.execute(
                "SELECT * FROM effects WHERE effect_id=? ORDER BY sequence DESC LIMIT 1", (key,)
            ).fetchone()

    def _record(self, intake_id, request, status, result=None):
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("PRAGMA synchronous=FULL")
            database.execute(
                "INSERT INTO effects(effect_id, intake_id, request, status, result) VALUES(?,?,?,?,?)",
                (self.key(intake_id), intake_id, request, status, _canonical_json({"value": _json_value(result)})),
            )

    def status(self, intake_id: str) -> str | None:
        row = self._latest(self.key(intake_id))
        return row["status"] if row else None

    def lookup_outcome(self, intake_id: str) -> Outcome:
        """Check the provider even if execution stopped before the local intent."""
        try:
            outcome = self.lookup(self.key(intake_id))
        except (OSError, ValueError):
            return "unknown"
        if type(outcome) is not str or outcome not in ("applied", "not_applied"):
            return "unknown"
        return outcome

    def reconcile(self, intake_id: str) -> str:
        """Persist provider evidence only. Never invoke prepare or commit here."""
        key = self.key(intake_id)
        row = self._latest(key)
        if row is None:
            raise KeyError(intake_id)
        if row["status"] not in ("intent", "unknown"):
            return row["status"]
        outcome = self.lookup_outcome(intake_id)
        self._record(intake_id, row["request"], outcome)
        return outcome

    @staticmethod
    def _request(action: Any) -> str:
        return _canonical_json(_json_value({"action_id": action.action_id, "payload": action.payload}))

    def prepare(self, action: Any, state: Any, *, intake_id: str | None = None):
        key = self.key(intake_id or "")
        request = self._request(action)
        row = self._latest(key)
        if row and (row["request"] != request or row["status"] != "not_applied"):
            raise EffectUncertain(f"effect {key} blocked: {row['status']} or mismatched request")
        effect = self.provider(key)
        sequence = row["sequence"] if row else None
        return key, (intake_id, request, sequence, effect, effect.prepare(action, state))

    def commit(self, effect_id: str, prepared: Any, action: Any) -> EffectReceipt:
        intake_id, request, sequence, effect, value = prepared
        row = self._latest(effect_id)
        if (effect_id != self.key(intake_id) or request != self._request(action)
                or sequence != (row["sequence"] if row else None)
                or (row and row["status"] != "not_applied")):
            effect.abort(value)
            raise EffectUncertain("invalid or already used effect key")
        self._record(intake_id, request, "intent")
        receipt = TwoPhaseExecutor(effect).commit(effect_id, value, action)
        if not receipt.committed:
            self._record(intake_id, request, "unknown")
            raise EffectUncertain(receipt.reason)
        self._record(intake_id, request, "applied", receipt.result)
        return receipt

    def compensate(self, receipt: EffectReceipt) -> EffectReceipt:
        row = self._latest(receipt.effect_id)
        if not receipt.committed or not row or row["status"] != "applied":
            return receipt
        self._record(row["intake_id"], row["request"], "compensating")
        result = TwoPhaseExecutor(self.provider(receipt.effect_id)).compensate(receipt)
        status = "compensation_required" if result.compensation_required else "compensated"
        self._record(row["intake_id"], row["request"], status)
        return result