"""Durable, single-writer intake journal for restart-safe CCE queues.

Accepted inputs are fsynced before acknowledgement. Claimed inputs are never
silently replayed after a restart: they must be reconciled against the CCE
trajectory or explicitly resolved by an operator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

SCHEMA = "nsa.intake.v1"
GENESIS_HASH = hashlib.sha256(b"nsa.intake.v1:genesis").hexdigest()


def _json_value(value: Any, *, path: str = "payload") -> Any:
    """Normalize only deterministic JSON values; reject lossy object coercion."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} mapping keys must be strings")
            normalized[key] = _json_value(item, path=f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_json_value(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{path} contains a non-JSON value: {type(value).__name__}")


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _hash_record(value: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


class DurableIntakeJournal:
    """Append-only intake state machine backed by a hash-chained JSONL file.

    State transitions:
      accepted -> claimed -> processed
                          -> uncertain -> processed (operator says applied)
                                      -> accepted (operator says not applied)

    The per-instance lock serializes threads using this object. It does not
    coordinate multiple processes or independent instances writing one path.
    The hash chain detects edits/reordering in the retained file but has no
    external trusted anchor, so whole-file replacement and tail truncation are
    outside this journal's integrity guarantee.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._records: list[dict[str, Any]] = []
        self._last_hash = GENESIS_HASH
        self._next_sequence = 1
        self._load_and_verify()

    def _load_and_verify(self) -> None:
        if not self.path.exists():
            return
        previous_hash = GENESIS_HASH
        expected_sequence = 1
        entries: dict[str, dict[str, Any]] = {}
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid intake journal line {line_number}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"invalid intake journal record at line {line_number}")
                if record.get("schema") != SCHEMA:
                    raise ValueError(f"unsupported intake journal schema at line {line_number}")
                if type(record.get("sequence")) is not int or record["sequence"] != expected_sequence:
                    raise ValueError(f"intake journal sequence mismatch at line {line_number}")
                if record.get("previous_hash") != previous_hash:
                    raise ValueError(f"intake journal previous-hash mismatch at line {line_number}")
                stored_hash = record.get("record_hash")
                payload = {key: value for key, value in record.items() if key != "record_hash"}
                try:
                    calculated_hash = _hash_record(payload)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"non-canonical intake record at line {line_number}: {exc}") from exc
                if not isinstance(stored_hash, str) or stored_hash != calculated_hash:
                    raise ValueError(f"intake journal record-hash mismatch at line {line_number}")

                intake_id = record.get("intake_id")
                status = record.get("status")
                if not isinstance(intake_id, str) or not intake_id:
                    raise ValueError(f"invalid intake id at line {line_number}")
                if status not in {"accepted", "claimed", "processed", "uncertain"}:
                    raise ValueError(f"invalid intake status at line {line_number}")
                current = entries.get(intake_id)
                if status == "accepted":
                    raw_payload = record.get("payload")
                    if not isinstance(raw_payload, dict):
                        raise ValueError(f"accepted intake has no payload at line {line_number}")
                    normalized = _json_value(raw_payload)
                    resolution = record.get("resolution")
                    if current is None:
                        if resolution is not None:
                            raise ValueError(f"new intake cannot have a resolution at line {line_number}")
                    elif current["status"] != "uncertain" or resolution != "not_applied":
                        raise ValueError(f"invalid accepted transition at line {line_number}")
                    elif normalized != current["payload"]:
                        raise ValueError(f"requeued intake payload changed at line {line_number}")
                    entries[intake_id] = {
                        "status": "accepted",
                        "payload": normalized,
                        "accepted_sequence": expected_sequence,
                        "resolution": None,
                    }
                elif status == "claimed":
                    if current is None or current["status"] != "accepted" or "payload" in record:
                        raise ValueError(f"invalid claimed transition at line {line_number}")
                    current["status"] = "claimed"
                elif status == "processed":
                    if current is None or current["status"] not in {"accepted", "claimed", "uncertain"}:
                        raise ValueError(f"invalid processed transition at line {line_number}")
                    resolution = record.get("resolution")
                    if current["status"] == "claimed" and resolution is not None:
                        raise ValueError(f"claimed intake cannot carry a resolution at line {line_number}")
                    if current["status"] == "accepted" and resolution != "trajectory":
                        raise ValueError(f"accepted intake requires trajectory reconciliation at line {line_number}")
                    if current["status"] == "uncertain" and resolution not in {"applied", "trajectory"}:
                        raise ValueError(f"uncertain intake requires an explicit applied or trajectory resolution at line {line_number}")
                    current["status"] = "processed"
                    current["resolution"] = resolution
                elif status == "uncertain":
                    if current is None or current["status"] != "claimed":
                        raise ValueError(f"invalid uncertain transition at line {line_number}")
                    current["status"] = "uncertain"

                records.append(record)
                previous_hash = stored_hash
                expected_sequence += 1

        self._entries = entries
        self._records = records
        self._last_hash = previous_hash
        self._next_sequence = expected_sequence

    def _append(
        self,
        intake_id: str,
        status: str,
        *,
        payload: dict[str, Any] | None = None,
        resolution: str | None = None,
        detail: str | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "schema": SCHEMA,
            "sequence": self._next_sequence,
            "intake_id": intake_id,
            "status": status,
            "previous_hash": self._last_hash,
        }
        if payload is not None:
            record["payload"] = _json_value(payload)
        if resolution is not None:
            record["resolution"] = resolution
        if detail is not None:
            record["detail"] = detail
        record["record_hash"] = _hash_record(record)
        line = _canonical_json(record) + "\n"
        created = not self.path.exists()
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        if created and os.name != "nt":
            directory_fd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        self._records.append(record)
        self._last_hash = record["record_hash"]
        self._next_sequence += 1

    def accept(self, payload: Mapping[str, Any], *, intake_id: str | None = None) -> str:
        """Persist and fsync an input before returning its stable intake ID."""
        normalized = _json_value(payload)
        if not isinstance(normalized, dict):
            raise TypeError("intake payload must be a mapping")
        identifier = intake_id or uuid4().hex
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("intake_id must be a non-empty string")
        with self._lock:
            if identifier in self._entries:
                raise ValueError(f"duplicate intake id: {identifier}")
            self._append(identifier, "accepted", payload=normalized)
            self._entries[identifier] = {
                "status": "accepted",
                "payload": normalized,
                "accepted_sequence": self._next_sequence - 1,
                "resolution": None,
            }
        return identifier

    def claim(self, intake_id: str) -> None:
        """Durably record that execution is beginning before invoking CCE."""
        with self._lock:
            entry = self._entries.get(intake_id)
            if entry is None or entry["status"] != "accepted":
                raise ValueError(f"intake is not claimable: {intake_id}")
            self._append(intake_id, "claimed")
            entry["status"] = "claimed"

    def mark_processed(self, intake_id: str, *, detail: str | None = None) -> None:
        with self._lock:
            entry = self._entries.get(intake_id)
            if entry is None or entry["status"] != "claimed":
                raise ValueError(f"intake is not processable: {intake_id}")
            self._append(intake_id, "processed", detail=detail)
            entry["status"] = "processed"

    def mark_uncertain(self, intake_id: str, *, detail: str = "no matching CCE trajectory receipt") -> None:
        with self._lock:
            entry = self._entries.get(intake_id)
            if entry is None or entry["status"] != "claimed":
                raise ValueError(f"intake is not in-flight: {intake_id}")
            self._append(intake_id, "uncertain", detail=detail)
            entry["status"] = "uncertain"

    def reconcile(self, processed_ids: Iterable[str]) -> tuple[str, ...]:
        """Resolve claimed inputs against intake IDs found in verified CCE replay.

        Accepted/uncertain entries with matching trajectory events are reconciled
        as processed. Unmatched claimed entries become uncertain and are never
        auto-replayed; accepted entries remain safe to replay.
        """
        processed = set(processed_ids)
        with self._lock:
            uncertain = []
            for intake_id, entry in tuple(self._entries.items()):
                status = entry["status"]
                if intake_id in processed:
                    if status == "claimed":
                        self.mark_processed(intake_id, detail="reconciled from verified CCE trajectory")
                    elif status in {"accepted", "uncertain"}:
                        self._append(
                            intake_id,
                            "processed",
                            resolution="trajectory",
                            detail="reconciled from verified CCE trajectory",
                        )
                        entry["status"] = "processed"
                        entry["resolution"] = "trajectory"
                elif status == "claimed":
                    self.mark_uncertain(intake_id)
                    uncertain.append(intake_id)
            return tuple(uncertain)

    def resolve_uncertain(self, intake_id: str, *, outcome: str) -> None:
        """Require an explicit operator decision before an uncertain input is retried."""
        if outcome not in {"applied", "not_applied"}:
            raise ValueError("outcome must be 'applied' or 'not_applied'")
        with self._lock:
            entry = self._entries.get(intake_id)
            if entry is None or entry["status"] != "uncertain":
                raise ValueError(f"intake is not uncertain: {intake_id}")
            if outcome == "applied":
                self._append(intake_id, "processed", resolution="applied")
                entry["status"] = "processed"
                entry["resolution"] = "applied"
            else:
                self._append(
                    intake_id,
                    "accepted",
                    payload=entry["payload"],
                    resolution="not_applied",
                )
                entry["status"] = "accepted"
                entry["accepted_sequence"] = self._next_sequence - 1
                entry["resolution"] = None

    def pending(self) -> tuple[tuple[str, dict[str, Any]], ...]:
        with self._lock:
            accepted = [
                (entry["accepted_sequence"], intake_id, copy.deepcopy(entry["payload"]))
                for intake_id, entry in self._entries.items()
                if entry["status"] == "accepted"
            ]
            return tuple((intake_id, payload) for _, intake_id, payload in sorted(accepted))

    def uncertain_payload(self, intake_id: str) -> dict[str, Any]:
        with self._lock:
            entry = self._entries.get(intake_id)
            if entry is None or entry["status"] != "uncertain":
                raise ValueError(f"intake {intake_id!r} is not uncertain")
            return copy.deepcopy(entry["payload"])

    def status(self, intake_id: str) -> str | None:
        with self._lock:
            entry = self._entries.get(intake_id)
            return entry["status"] if entry is not None else None

    @property
    def intake_ids(self) -> tuple[str, ...]:
        """All stable IDs retained in this intake journal, including terminal entries."""
        with self._lock:
            return tuple(self._entries)

    @property
    def trajectory_processed_ids(self) -> tuple[str, ...]:
        """Processed IDs whose completion must be evidenced by the CCE trajectory."""
        with self._lock:
            return tuple(
                key for key, value in self._entries.items()
                if value["status"] == "processed" and value.get("resolution") in (None, "trajectory")
            )

    @property
    def inflight_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(key for key, value in self._entries.items() if value["status"] == "claimed")

    @property
    def uncertain_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(key for key, value in self._entries.items() if value["status"] == "uncertain")

    @property
    def processed_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(key for key, value in self._entries.items() if value["status"] == "processed")

    def verify(self) -> tuple[bool, str]:
        with self._lock:
            try:
                # Re-read with the same strict replay path to detect on-disk changes.
                self._load_and_verify()
            except (OSError, TypeError, ValueError) as exc:
                return False, str(exc)
            return True, f"verified {len(self._records)} intake journal records"


__all__ = ["DurableIntakeJournal"]
