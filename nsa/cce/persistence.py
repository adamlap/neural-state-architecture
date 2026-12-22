"""Durable trajectory journaling, hash-chain verification and replay."""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Optional

from nsa.cce.events import CognitiveEvent, EventKind
from nsa.cce.trajectory import CognitiveTrajectory, TrajectoryRecord
from nsa.core.state import CanonicalState
from nsa.core.state_codec import decode_state, encode_state
from nsa.core.transition import TransitionReceipt, state_digest


LEGACY_SCHEMA = "nsa.trajectory.v2"
CURRENT_SCHEMA = "nsa.trajectory.v3"
GENESIS_HASH = hashlib.sha256(b"nsa.trajectory.v3:genesis").hexdigest()


def _jsonable(value):
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        try:
            return value.value
        except Exception:
            pass
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return _jsonable(value.__dict__)
    return value


def _canonical_json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _record_hash(value: dict) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def record_to_dict(record: TrajectoryRecord, *, state: CanonicalState | None = None) -> dict:
    payload = {
        "journal_schema": CURRENT_SCHEMA,
        "step": record.step,
        "state_digest": record.state_digest,
        "receipt": _jsonable(asdict(record.receipt)) if record.receipt else None,
        "events": [
            {
                "kind": event.kind.value,
                "step": event.step,
                "event_id": event.event_id,
                "payload": _jsonable(event.payload),
                "source": event.source,
                "timestamp": event.timestamp,
            }
            for event in record.events
        ],
    }
    if state is not None:
        if state.step != record.step or state_digest(state) != record.state_digest:
            raise ValueError("supplied state does not match trajectory record")
        payload["canonical_state"] = encode_state(state)
    return payload


class TrajectoryJournal:
    """Single-writer JSONL journal with hash-chain verification and trajectory replay.

    The process-local lock serializes threads, not multiple processes. The hash chain
    detects edits/reordering within a retained file, but without an external trusted
    anchor it does not prevent whole-file replacement or tail truncation.
    """

    def __init__(self, path: str | Path, *, persist_state: bool = True, fsync: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.persist_state = persist_state
        self.fsync = bool(fsync)
        self._lock = threading.RLock()
        self._anchor_loaded = False
        self._last_hash = GENESIS_HASH

    def _ensure_chain_anchor(self) -> None:
        if self._anchor_loaded:
            return
        verified, reason = self.verify()
        if not verified:
            raise ValueError(f"cannot append to invalid trajectory journal: {reason}")
        existing = self.records()
        if existing:
            last = existing[-1]
            schema = last.get("journal_schema")
            if schema == CURRENT_SCHEMA:
                previous_hash = last.get("record_hash")
                if not isinstance(previous_hash, str):
                    raise ValueError("cannot append: latest journal record has no record hash")
                self._last_hash = previous_hash
            elif schema == LEGACY_SCHEMA:
                # The legacy prefix is not retroactively authenticated; this anchors
                # the new v3 chain to the exact final v2 record as observed at upgrade.
                self._last_hash = _record_hash(last)
            else:
                raise ValueError(f"cannot append after unsupported journal schema: {schema!r}")
        self._anchor_loaded = True

    def append(self, record: TrajectoryRecord, *, state: CanonicalState | None = None) -> None:
        payload = record_to_dict(record, state=state if self.persist_state else None)
        with self._lock:
            self._ensure_chain_anchor()
            payload["previous_hash"] = self._last_hash
            payload["record_hash"] = _record_hash(payload)
            created = not self.path.exists()
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                handle.write(_canonical_json(payload) + "\n")
                handle.flush()
                if self.fsync:
                    os.fsync(handle.fileno())
            if created and self.fsync and os.name != "nt":
                directory_fd = os.open(str(self.path.parent), os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)

            self._last_hash = payload["record_hash"]

    def records(self) -> tuple[dict, ...]:
        with self._lock:
            if not self.path.exists():
                return ()
            result = []
            with self.path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        result.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid trajectory journal line {line_number}: {exc}") from exc
            return tuple(result)

    def latest_state(self, *, allow_legacy: bool = False) -> CanonicalState | None:
        with self._lock:
            verified, reason = self.verify()
            if not verified:
                raise ValueError(reason)
            if "legacy v2" in reason and not allow_legacy:
                raise ValueError("legacy v2 journal has no historical hash chain; pass allow_legacy=True to read state")
            records = self.records()
            if not records:
                return None
            snapshot = records[-1].get("canonical_state")
            return decode_state(snapshot) if snapshot is not None else None

    def verify(self, state: Optional[CanonicalState] = None) -> tuple[bool, str]:
        records = self.records()
        previous_step = -1
        previous_hash = GENESIS_HASH
        saw_v3 = False
        saw_legacy = False
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                return False, f"invalid journal record at index {index}"
            schema = record.get("journal_schema")
            if schema not in (LEGACY_SCHEMA, CURRENT_SCHEMA):
                return False, f"unsupported journal schema at record {index}: {schema!r}"
            step, digest = record.get("step"), record.get("state_digest")
            if type(step) is not int or step < 0 or step < previous_step:
                return False, f"trajectory step ordering violated at record {index}"
            if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                return False, f"invalid state digest at record {index}"
            snapshot = record.get("canonical_state")
            if snapshot is not None:
                try:
                    restored = decode_state(snapshot)
                except Exception as exc:
                    return False, f"state snapshot invalid at record {index}: {exc}"
                if restored.step != step or state_digest(restored) != digest:
                    return False, f"state snapshot digest mismatch at record {index}"

            if schema == LEGACY_SCHEMA:
                if saw_v3:
                    return False, f"legacy record appears after hash-chained record at index {index}"
                saw_legacy = True
                # v2 has no hash fields; compute a deterministic anchor for a later v3 chain.
                try:
                    previous_hash = _record_hash(record)
                except (TypeError, ValueError) as exc:
                    return False, f"legacy journal record is not canonical JSON at record {index}: {exc}"
            else:
                saw_v3 = True
                if record.get("previous_hash") != previous_hash:
                    return False, f"journal previous-hash mismatch at record {index}"
                stored_hash = record.get("record_hash")
                payload = {key: value for key, value in record.items() if key != "record_hash"}
                try:
                    calculated_hash = _record_hash(payload)
                except (TypeError, ValueError) as exc:
                    return False, f"journal record is not canonical JSON at record {index}: {exc}"
                if not isinstance(stored_hash, str) or stored_hash != calculated_hash:
                    return False, f"journal record-hash mismatch at record {index}"
                previous_hash = stored_hash
            previous_step = step

        if state is not None and records and records[-1]["state_digest"] != state_digest(state):
            return False, "latest journal digest does not match supplied canonical state"
        if not records:
            return True, "empty trajectory journal"
        if saw_legacy and saw_v3:
            return True, "v3 hash chain verified; legacy v2 prefix is not fully authenticated"
        if saw_legacy:
            return True, "legacy v2 journal structurally verified; no historical hash chain"
        return True, "trajectory journal hash chain verified"

    def replay_trajectory(self, *, allow_legacy: bool = False) -> CognitiveTrajectory:
        """Reconstruct trajectory records; legacy v2 requires explicit opt-in."""
        with self._lock:
            verified, reason = self.verify()
            if not verified:
                raise ValueError(reason)
            if "legacy v2" in reason and not allow_legacy:
                raise ValueError("legacy v2 journal has no historical hash chain; pass allow_legacy=True to replay")
            raw_records = self.records()
            if not raw_records:
                raise ValueError("cannot replay an empty trajectory journal")

            restored_records: list[TrajectoryRecord] = []
            seen_event_ids: set[str] = set()
            previous_digest: str | None = None
            previous_step: int | None = None
            receipt_fields = {field.name for field in fields(TransitionReceipt)}
            for record_index, raw_record in enumerate(raw_records):
                step = raw_record["step"]
                digest = raw_record["state_digest"]
                raw_events = raw_record.get("events", [])
                if not isinstance(raw_events, list):
                    raise ValueError(f"events must be a list at journal record {record_index}")
                events: list[CognitiveEvent] = []
                for event_index, raw_event in enumerate(raw_events):
                    if not isinstance(raw_event, dict):
                        raise ValueError(f"invalid event at journal record {record_index}, event {event_index}")
                    try:
                        kind = EventKind(raw_event["kind"])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"unknown event kind at journal record {record_index}, event {event_index}") from exc
                    event_step = raw_event.get("step")
                    event_id = raw_event.get("event_id")
                    payload = raw_event.get("payload", {})
                    source = raw_event.get("source", "unknown")
                    timestamp = raw_event.get("timestamp")
                    if type(event_step) is not int or event_step < 0 or event_step > step:
                        raise ValueError(f"invalid event step at journal record {record_index}, event {event_index}")
                    if not isinstance(event_id, str) or not event_id or event_id in seen_event_ids:
                        raise ValueError(f"missing or duplicate event id at journal record {record_index}, event {event_index}")
                    if not isinstance(payload, dict) or (source is not None and not isinstance(source, str)):
                        raise ValueError(f"invalid event payload/source at journal record {record_index}, event {event_index}")
                    if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
                        raise ValueError(f"invalid event timestamp at journal record {record_index}, event {event_index}")
                    seen_event_ids.add(event_id)
                    events.append(
                        CognitiveEvent(
                            kind=kind,
                            step=event_step,
                            event_id=event_id,
                            payload=payload,
                            source=source,
                            timestamp=float(timestamp),
                        )
                    )

                raw_receipt = raw_record.get("receipt")
                receipt = None
                if raw_receipt is not None:
                    if not isinstance(raw_receipt, dict) or set(raw_receipt) != receipt_fields:
                        raise ValueError(f"invalid receipt schema at journal record {record_index}")
                    try:
                        receipt = TransitionReceipt(**raw_receipt)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"invalid receipt at journal record {record_index}: {exc}") from exc
                    if (
                        not isinstance(receipt.action_id, str)
                        or not receipt.action_id
                        or not isinstance(receipt.reason, str)
                        or type(receipt.committed) is not bool
                        or type(receipt.step) is not int
                        or receipt.step != step
                        or type(receipt.timestamp) not in (int, float)
                        or not math.isfinite(receipt.timestamp)
                        or receipt.target_digest != digest
                        or any(
                            not isinstance(value, str)
                            or len(value) != 64
                            or any(ch not in "0123456789abcdef" for ch in value)
                            for value in (receipt.source_digest, receipt.target_digest, receipt.proposal_digest)
                        )
                    ):
                        raise ValueError(f"invalid receipt data at journal record {record_index}")
                    if previous_digest is not None:
                        if receipt.source_digest != previous_digest:
                            raise ValueError(f"receipt source digest mismatch at journal record {record_index}")
                        if receipt.committed and step != previous_step + 1:
                            raise ValueError(f"committed receipt step mismatch at journal record {record_index}")
                        if not receipt.committed and (
                            step != previous_step or receipt.target_digest != receipt.source_digest
                        ):
                            raise ValueError(f"rejected receipt changed state at journal record {record_index}")
                restored_records.append(TrajectoryRecord(step, digest, receipt, tuple(events)))
                previous_digest = digest
                previous_step = step

            return CognitiveTrajectory.from_records(restored_records)

    def restore_snapshot(self, *, allow_legacy: bool = False) -> tuple[CanonicalState | None, CognitiveTrajectory | None]:
        """Atomically verify and reconstruct state/trajectory; legacy v2 requires explicit opt-in."""
        with self._lock:
            verified, reason = self.verify()
            if not verified:
                raise ValueError(reason)
            if "legacy v2" in reason and not allow_legacy:
                raise ValueError("legacy v2 journal has no historical hash chain; pass allow_legacy=True to restore")
            records = self.records()
            if not records:
                return None, None
            state = self.latest_state(allow_legacy=allow_legacy)
            trajectory = self.replay_trajectory(allow_legacy=allow_legacy)
            return state, trajectory

    def replay_states(self, *, allow_legacy: bool = False) -> tuple[CanonicalState, ...]:
        with self._lock:
            verified, reason = self.verify()
            if not verified:
                raise ValueError(reason)
            if "legacy v2" in reason and not allow_legacy:
                raise ValueError("legacy v2 journal has no historical hash chain; pass allow_legacy=True to replay states")
            states = []
            for index, record in enumerate(self.records()):
                snapshot = record.get("canonical_state")
                if snapshot is None:
                    raise ValueError(f"record {index} has no canonical state snapshot")
                states.append(decode_state(snapshot))
            return tuple(states)

    def append_trajectory(self, trajectory: CognitiveTrajectory) -> None:
        for record in trajectory.records:
            self.append(record)


__all__ = ["TrajectoryJournal", "record_to_dict"]
