"""Canonical CCE runtime composition."""
from __future__ import annotations

import math
import threading
from contextlib import contextmanager
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Callable

from nsa.cce.async_transaction import AsyncCognitiveTransactionEngine
from nsa.cce.effect_recovery import EffectUncertain, RecoverableEffectExecutor
from nsa.cce.effects import TwoPhaseExecutor
from nsa.cce.engine import CCEStatus, ContinuousCognitiveEngine
from nsa.cce.events import CognitiveEvent, EventKind
from nsa.cce.intake import DurableIntakeJournal
from nsa.cce.persistence import TrajectoryJournal
from nsa.cce.trajectory import CognitiveTrajectory, TrajectoryRecord
from nsa.cce.transaction import CognitiveTransaction, CognitiveTransactionEngine
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.capabilities import CapabilityAuthority, CapabilityToken
from nsa.core.state import CanonicalState, CognitiveStateUpdate
from nsa.core.transition import TransitionReceipt, state_digest
from nsa.cognition.system_one_runtime import SystemOneController


@dataclass(frozen=True)
class TrajectorySnapshot:
    """Immutable public view of the canonical CCE trajectory."""

    records: tuple[TrajectoryRecord, ...]

    @property
    def latest(self) -> TrajectoryRecord:
        return self.records[-1]

    def events(self, kind: EventKind | None = None) -> tuple[CognitiveEvent, ...]:
        events = tuple(event for record in self.records for event in record.events)
        if kind is None:
            return events
        return tuple(event for event in events if event.kind == kind)

    def replay_digests(self) -> tuple[str, ...]:
        return tuple(record.state_digest for record in self.records)



def _freeze_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_payload(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_payload(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_payload(item) for item in value)
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def _snapshot_record(record: TrajectoryRecord) -> TrajectoryRecord:
    events = tuple(
        CognitiveEvent(
            kind=event.kind,
            step=event.step,
            event_id=event.event_id,
            payload=_freeze_payload(event.payload),
            source=event.source,
            timestamp=event.timestamp,
        )
        for event in record.events
    )
    return TrajectoryRecord(record.step, record.state_digest, record.receipt, events)


class CCESchedulerView:
    """Read-only scheduler control surface; never exposes set_state or internals."""

    __slots__ = ("_runtime",)

    def __init__(self, runtime: "CanonicalCCERuntime") -> None:
        object.__setattr__(self, "_runtime", runtime)

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise AttributeError("CCE scheduler view is read-only")

    @property
    def state(self) -> CanonicalState:
        return self._runtime.state

    def tick(self) -> bool:
        return self._runtime._scheduler.tick()

    def start(self) -> bool:
        return self._runtime.start()

    def stop(self, timeout: float | None = None) -> bool:
        return self._runtime.stop(timeout=timeout)

    def set_enabled(self, enabled: bool) -> None:
        self._runtime.set_enabled(enabled)

    def status(self) -> CCEStatus:
        return self._runtime.status()


@dataclass(frozen=True)
class TickInput:
    observation: Any = None
    semantic_update: Any = None
    soft_updates: Mapping[str, float] | None = None
    action_candidates: tuple[ActionCandidate, ...] = ()
    action_id: str = "cognitive_tick"
    reason: str = "CCE state transition"
    provenance_source: str | None = None
    evidence_id: str | None = None
    metadata: Mapping[str, Any] | None = None
    cognitive_update: CognitiveStateUpdate | None = None



@dataclass(frozen=True)
class PendingIntake:
    intake_id: str | None
    tick: TickInput


def _json_safe(value: Any, *, path: str = "tick") -> Any:
    """Normalize deterministic JSON values for durable TickInput persistence."""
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
            normalized[key] = _json_safe(item, path=f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{path} contains a non-JSON value: {type(value).__name__}")


def _encode_tick_input(tick: TickInput) -> dict[str, Any]:
    if not isinstance(tick.action_id, str) or not isinstance(tick.reason, str):
        raise TypeError("TickInput action_id and reason must be strings")
    if tick.provenance_source is not None and not isinstance(tick.provenance_source, str):
        raise TypeError("TickInput provenance_source must be a string or null")
    if tick.evidence_id is not None and not isinstance(tick.evidence_id, str):
        raise TypeError("TickInput evidence_id must be a string or null")
    if tick.metadata is not None and not isinstance(tick.metadata, Mapping):
        raise TypeError("TickInput metadata must be a mapping or null")
    if tick.cognitive_update is not None and not isinstance(tick.cognitive_update, CognitiveStateUpdate):
        raise TypeError("TickInput cognitive_update must be CognitiveStateUpdate or null")
    if tick.soft_updates is not None:
        if not isinstance(tick.soft_updates, Mapping):
            raise TypeError("TickInput soft_updates must be a mapping or null")
        for key, value in tick.soft_updates.items():
            if not isinstance(key, str) or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("TickInput soft_updates must contain finite numeric values with string keys")
    if not isinstance(tick.action_candidates, (list, tuple)):
        raise TypeError("TickInput action_candidates must be a sequence")
    encoded_candidates = []
    for index, candidate in enumerate(tick.action_candidates):
        if not isinstance(candidate, ActionCandidate):
            raise TypeError(f"action_candidates[{index}] must be an ActionCandidate")
        if not isinstance(candidate.action_id, str):
            raise TypeError(f"action_candidates[{index}].action_id must be a string")
        if (
            type(candidate.expected_utility) not in (int, float)
            or type(candidate.risk) not in (int, float)
            or not math.isfinite(candidate.expected_utility)
            or not math.isfinite(candidate.risk)
        ):
            raise ValueError(f"action_candidates[{index}] must have finite numeric scores")
        if type(candidate.reversible) is not bool:
            raise TypeError(f"action_candidates[{index}].reversible must be a bool")
        if not all(isinstance(capability, str) for capability in candidate.required_capabilities):
            raise TypeError(f"action_candidates[{index}].required_capabilities must be strings")
        encoded_candidates.append(
            {
                "action_id": candidate.action_id,
                "payload": _json_safe(candidate.payload, path=f"action_candidates[{index}].payload"),
                "expected_utility": float(candidate.expected_utility),
                "risk": float(candidate.risk),
                "reversible": candidate.reversible,
                "required_capabilities": list(candidate.required_capabilities),
            }
        )
    return {
        "schema": "nsa.tick-input.v4",
        "observation": _json_safe(tick.observation, path="observation"),
        "semantic_update": _json_safe(tick.semantic_update, path="semantic_update"),
        "soft_updates": _json_safe(tick.soft_updates, path="soft_updates"),
        "cognitive_update": (None if tick.cognitive_update is None else {
            "working": _json_safe(tick.cognitive_update.working, path="cognitive_update.working"),
            "self_state": _json_safe(tick.cognitive_update.self_state, path="cognitive_update.self_state"),
            "goal": _json_safe(tick.cognitive_update.goal, path="cognitive_update.goal"),
            "uncertainty": tick.cognitive_update.uncertainty,
            "elapsed_seconds": tick.cognitive_update.elapsed_seconds,
            "source": tick.cognitive_update.source,
            "expected_step": tick.cognitive_update.expected_step,
            "mode": tick.cognitive_update.mode,
            "working_delta": _json_safe(tick.cognitive_update.working_delta, path="cognitive_update.working_delta"),
            "goal_delta": _json_safe(tick.cognitive_update.goal_delta, path="cognitive_update.goal_delta"),
            "learning_rate": tick.cognitive_update.learning_rate,
            "decay": tick.cognitive_update.decay,
        }),
        "action_candidates": encoded_candidates,
        "action_id": tick.action_id,
        "reason": tick.reason,
        "provenance_source": tick.provenance_source,
        "evidence_id": tick.evidence_id,
        "metadata": _json_safe(tick.metadata, path="metadata"),
    }

def _decode_tick_input(payload: Mapping[str, Any]) -> TickInput:
    common = {
        "schema", "observation", "semantic_update", "soft_updates", "action_candidates",
        "action_id", "reason", "provenance_source", "evidence_id", "metadata",
    }
    schema = payload.get("schema")
    if schema == "nsa.tick-input.v1":
        expected = common
    elif schema in {"nsa.tick-input.v2", "nsa.tick-input.v3", "nsa.tick-input.v4"}:
        expected = common | {"cognitive_update"}
    else:
        raise ValueError("unsupported durable TickInput schema")
    if set(payload) != expected:
        raise ValueError("unsupported durable TickInput schema")
    soft_updates = payload["soft_updates"]
    if soft_updates is not None:
        if not isinstance(soft_updates, Mapping):
            raise ValueError("durable soft_updates must be a mapping or null")
        normalized_soft_updates = {}
        for key, value in soft_updates.items():
            if not isinstance(key, str) or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("durable soft_updates must contain finite numeric values with string keys")
            normalized_soft_updates[key] = float(value)
        soft_updates = normalized_soft_updates
    raw_cognitive = payload.get("cognitive_update")
    cognitive_update = None
    if raw_cognitive is not None:
        expected_cognitive = {"working", "self_state", "goal", "uncertainty", "elapsed_seconds", "source"}
        if schema in {"nsa.tick-input.v3", "nsa.tick-input.v4"}:
            expected_cognitive = expected_cognitive | {"expected_step"}
        if schema == "nsa.tick-input.v4":
            expected_cognitive = expected_cognitive | {"mode", "working_delta", "goal_delta", "learning_rate", "decay"}
        if not isinstance(raw_cognitive, Mapping) or set(raw_cognitive) != expected_cognitive:
            raise ValueError("invalid durable cognitive_update")
        vectors = {}
        vector_names = ["working", "self_state", "goal"]
        if schema == "nsa.tick-input.v4":
            vector_names.extend(["working_delta", "goal_delta"])
        for name in vector_names:
            values = raw_cognitive[name]
            if values is not None and (not isinstance(values, list) or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError(f"invalid durable cognitive_update.{name}")
            vectors[name] = None if values is None else tuple(float(v) for v in values)
        uncertainty = raw_cognitive["uncertainty"]
        elapsed = raw_cognitive["elapsed_seconds"]
        source = raw_cognitive["source"]
        if uncertainty is not None and (type(uncertainty) not in (int, float) or not math.isfinite(uncertainty)):
            raise ValueError("invalid durable cognitive_update.uncertainty")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or not isinstance(source, str):
            raise ValueError("invalid durable cognitive_update metadata")
        expected_step = raw_cognitive.get("expected_step")
        if expected_step is not None and (type(expected_step) is not int or expected_step < 0):
            raise ValueError("invalid durable cognitive_update.expected_step")
        mode = raw_cognitive.get("mode", "replace")
        learning_rate = raw_cognitive.get("learning_rate", 0.5)
        decay = raw_cognitive.get("decay", 0.15)
        if not isinstance(mode, str) or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or type(decay) not in (int, float) or not math.isfinite(decay):
            raise ValueError("invalid durable cognitive_update dynamics")
        cognitive_update = CognitiveStateUpdate(
            **vectors,
            uncertainty=None if uncertainty is None else float(uncertainty),
            elapsed_seconds=float(elapsed),
            source=source,
            expected_step=expected_step,
            mode=mode,
            learning_rate=float(learning_rate),
            decay=float(decay),
        )
    metadata = payload["metadata"]
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError("durable metadata must be a mapping or null")
    candidates = payload["action_candidates"]
    if not isinstance(candidates, list):
        raise ValueError("durable action_candidates must be a list")
    decoded_candidates = []
    candidate_keys = {
        "action_id", "payload", "expected_utility", "risk", "reversible", "required_capabilities",
    }
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping) or set(candidate) != candidate_keys:
            raise ValueError(f"invalid durable action candidate at index {index}")
        capabilities = candidate["required_capabilities"]
        if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
            raise ValueError(f"invalid required_capabilities at action candidate {index}")
        if type(candidate["reversible"]) is not bool:
            raise ValueError(f"invalid reversible flag at action candidate {index}")
        if not isinstance(candidate["action_id"], str):
            raise ValueError(f"invalid action_id at action candidate {index}")
        if (
            type(candidate["expected_utility"]) not in (int, float)
            or type(candidate["risk"]) not in (int, float)
            or not math.isfinite(candidate["expected_utility"])
            or not math.isfinite(candidate["risk"])
        ):
            raise ValueError(f"invalid numeric scores at action candidate {index}")
        decoded_candidates.append(
            ActionCandidate(
                action_id=candidate["action_id"],
                payload=candidate["payload"],
                expected_utility=float(candidate["expected_utility"]),
                risk=float(candidate["risk"]),
                reversible=candidate["reversible"],
                required_capabilities=tuple(capabilities),
            )
        )
    for field in ("action_id", "reason"):
        if not isinstance(payload[field], str):
            raise ValueError(f"durable {field} must be a string")
    for field in ("provenance_source", "evidence_id"):
        if payload[field] is not None and not isinstance(payload[field], str):
            raise ValueError(f"durable {field} must be a string or null")
    return TickInput(
        observation=payload["observation"],
        semantic_update=payload["semantic_update"],
        soft_updates=soft_updates,
        cognitive_update=cognitive_update,
        action_candidates=tuple(decoded_candidates),
        action_id=payload["action_id"],
        reason=payload["reason"],
        provenance_source=payload["provenance_source"],
        evidence_id=payload["evidence_id"],
        metadata=metadata,
    )


def _metadata_with_intake_id(item: PendingIntake) -> Mapping[str, Any] | None:
    metadata = dict(item.tick.metadata or {})
    if item.intake_id is not None:
        metadata["_nsa_intake_id"] = item.intake_id
    return metadata or None


class ConcurrentTransitionError(RuntimeError):
    """Raised when a second CCE state transition overlaps an active one."""


class PendingIntakeError(RuntimeError):
    """Raised when a state-changing operation would bypass queued intake."""


class CanonicalCCERuntime:
    """One serialized commit boundary over the sync and async transaction adapters.

    Intake via :meth:`submit` remains available while an external effect is running.
    The active transition owns the commit gate; a concurrent transition or restore
    fails fast rather than racing a stale state copy into the runtime.
    """

    def __init__(
        self,
        initial_state: CanonicalState,
        *,
        selector: Callable | None = None,
        system_one: SystemOneController | None = None,
        policy: Callable | None = None,
        safety_gate: Callable | None = None,
        executor: Callable | None = None,
        effect_executor: TwoPhaseExecutor | None = None,
        capability_authority: CapabilityAuthority | None = None,
        capability_tokens: Mapping[str, CapabilityToken] | None = None,
        journal: TrajectoryJournal | None = None,
        intake_journal: DurableIntakeJournal | None = None,
        interval_seconds: float = 0.1,
        enabled: bool = False,
        fail_closed: bool = True,
        tick_input_provider: Callable[[CanonicalState], TickInput | None] | None = None,
        on_state_commit: Callable[[CanonicalState], None] | None = None,
        max_pending: int = 1024,
    ) -> None:
        self.system_one = system_one
        self._recoverable_effects = (
            effect_executor if isinstance(effect_executor, RecoverableEffectExecutor) else None
        )
        if self._recoverable_effects is not None and intake_journal is None:
            raise ValueError("recoverable effects require durable intake")
        if selector is None and system_one is not None:
            selector = self._system_one_selector
        self._transaction_engine = CognitiveTransactionEngine(
            initial_state,
            selector=selector,
            policy=policy,
            safety_gate=safety_gate,
            executor=executor,
            effect_executor=effect_executor,
            capability_authority=capability_authority,
            capability_tokens=capability_tokens,
        )
        self._async_transaction_engine = AsyncCognitiveTransactionEngine(
            initial_state,
            selector=selector,
            policy=policy,
            safety_gate=safety_gate,
            capability_authority=capability_authority,
            capability_tokens=capability_tokens,
            trajectory=self._transaction_engine.trajectory,
            effect_executor=self._recoverable_effects,
        )
        self._journal = journal
        self._intake_journal = intake_journal
        self._view_lock = threading.Lock()
        self._view_source: CognitiveTrajectory | None = None
        self._view_last: TrajectoryRecord | None = None
        self._view: tuple[TrajectoryRecord, ...] = ()
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        self.max_pending = int(max_pending)
        if intake_journal is not None:
            if journal is None:
                raise ValueError("durable intake requires a trajectory journal")
            if not journal.persist_state:
                raise ValueError("durable intake requires trajectory state snapshots")
            if not journal.fsync:
                raise ValueError("durable intake requires an fsync-enabled trajectory journal")
            if journal.path.resolve() == intake_journal.path.resolve():
                raise ValueError("intake and trajectory journals must use different files")

        existing_trajectory = bool(journal and journal.records())
        if intake_journal is not None:
            durable_pending = intake_journal.pending()
            has_intake_history = bool(
                durable_pending
                or intake_journal.inflight_ids
                or intake_journal.uncertain_ids
                or intake_journal.processed_ids
            )
            if has_intake_history and not existing_trajectory:
                raise ValueError("durable intake history requires its matching trajectory journal")
            if len(durable_pending) > self.max_pending:
                raise OverflowError("recovered durable intake exceeds max_pending")
        else:
            durable_pending = ()

        self._pending: deque[PendingIntake] = deque(
            PendingIntake(intake_id, _decode_tick_input(payload))
            for intake_id, payload in durable_pending
        )
        self._pending_lock = threading.Lock()
        self._operation_lock = threading.Lock()
        self._recovery_required = bool(intake_journal is not None and existing_trajectory)
        self._start_after_recovery = bool(enabled and self._recovery_required)
        if self._recovery_required:
            enabled = False
        self._tick_input_provider = tick_input_provider
        self._on_state_commit = on_state_commit
        if journal is not None and not existing_trajectory:
            journal.append(self._transaction_engine.trajectory.records[0], state=initial_state)
        self._scheduler = ContinuousCognitiveEngine(
            initial_state,
            self._step,
            interval_seconds=interval_seconds,
            enabled=enabled,
            fail_closed=fail_closed,
        )
        self._scheduler_view = CCESchedulerView(self)

    def _system_one_selector(self, state, candidates):
        if not candidates or self.system_one is None:
            return None
        decision = self.system_one.choose_action(state, candidates)
        if not decision.passed_gate:
            return None
        return next(
            (candidate for candidate in candidates if candidate.action_id == decision.selected_choice),
            None,
        )

    def _take_pending(self, explicit: TickInput | None) -> PendingIntake | None:
        with self._pending_lock:
            if explicit is not None:
                if self._pending:
                    raise PendingIntakeError("process queued CCE intake before an explicit tick")
                return PendingIntake(None, explicit)
            if not self._pending:
                return None
            item = self._pending[0]
            if item.intake_id is not None:
                if self._intake_journal is None:
                    raise RuntimeError("durable intake item has no intake journal")
                # Claim is fsynced before removing the item or invoking any effect.
                self._intake_journal.claim(item.intake_id)
            return self._pending.popleft()

    def _sync_engine_views(
        self,
        state: CanonicalState,
        *,
        update_scheduler: bool = True,
        source: str = "sync",
    ) -> None:
        if source == "sync":
            self._async_transaction_engine._event_counter = self._transaction_engine._event_counter
        elif source == "async":
            self._transaction_engine._event_counter = self._async_transaction_engine._event_counter
        else:
            raise ValueError("source must be 'sync' or 'async'")
        self._async_transaction_engine.state = state
        if update_scheduler:
            self._scheduler.set_state(state)
        if self._on_state_commit is not None:
            self._on_state_commit(state)

    @property
    def state(self) -> CanonicalState:
        return self._transaction_engine.state

    @property
    def trajectory(self) -> TrajectorySnapshot:
        """Immutable view of the history; only records added since the last read are copied."""
        with self._view_lock:
            source = self._transaction_engine.trajectory
            records = source.records
            known = len(self._view)
            if (
                source is not self._view_source
                or len(records) < known
                or (known and records[known - 1] is not self._view_last)
            ):
                # A restore or truncation replaced the history.
                known, self._view = 0, ()
            if len(records) > known:
                self._view += tuple(_snapshot_record(record) for record in records[known:])
            self._view_source, self._view_last = source, records[-1]
            return TrajectorySnapshot(self._view)

    @property
    def records_durably(self) -> bool:
        """Whether committed transitions are appended to a trajectory journal."""
        return self._journal is not None

    @staticmethod
    def encode_trajectory_snapshot(trajectory: TrajectorySnapshot | CognitiveTrajectory) -> dict[str, Any]:
        """Encode immutable trajectory records for an atomic integrated checkpoint."""
        import json

        records = []
        for record in trajectory.records:
            records.append({
                "step": record.step,
                "state_digest": record.state_digest,
                "receipt": None if record.receipt is None else asdict(record.receipt),
                "events": [{
                    "kind": event.kind.value,
                    "step": event.step,
                    "event_id": event.event_id,
                    "payload": _json_safe(event.payload, path="trajectory.event.payload"),
                    "source": event.source,
                    "timestamp": event.timestamp,
                } for event in record.events],
            })
        snapshot = {"schema": "nsa.canonical-cce.trajectory.v1", "records": records}
        try:
            json.dumps(snapshot, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("canonical trajectory is not finite JSON data") from exc
        return snapshot

    def restore_trajectory_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore a validated in-memory trajectory matching the already restored state."""
        import math

        if self._journal is not None or self._intake_journal is not None:
            raise RuntimeError("journal-backed CCE runtimes must restore from their verified journal")
        if type(snapshot) is not dict or set(snapshot) != {"schema", "records"} or snapshot.get("schema") != "nsa.canonical-cce.trajectory.v1":
            raise ValueError("invalid canonical trajectory snapshot schema")
        raw_records = snapshot["records"]
        if type(raw_records) is not list or not raw_records or len(raw_records) > 1_000_000:
            raise ValueError("invalid canonical trajectory record list")
        receipt_fields = set(TransitionReceipt.__dataclass_fields__)
        records: list[TrajectoryRecord] = []
        event_ids: set[str] = set()
        event_counter = 0
        previous_step = -1
        previous_digest: str | None = None
        for index, raw in enumerate(raw_records):
            if type(raw) is not dict or set(raw) != {"step", "state_digest", "receipt", "events"}:
                raise ValueError(f"invalid canonical trajectory record {index}")
            step, digest = raw["step"], raw["state_digest"]
            if type(step) is not int or step < 0 or step < previous_step:
                raise ValueError(f"invalid canonical trajectory step at record {index}")
            if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"invalid canonical trajectory digest at record {index}")
            raw_events = raw["events"]
            if type(raw_events) is not list:
                raise ValueError(f"invalid canonical trajectory events at record {index}")
            events: list[CognitiveEvent] = []
            for event_index, item in enumerate(raw_events):
                if type(item) is not dict or set(item) != {"kind", "step", "event_id", "payload", "source", "timestamp"}:
                    raise ValueError(f"invalid canonical trajectory event at record {index}, event {event_index}")
                try:
                    kind = EventKind(item["kind"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"unknown canonical trajectory event kind at record {index}") from exc
                event_step, event_id = item["step"], item["event_id"]
                payload, source, timestamp = item["payload"], item["source"], item["timestamp"]
                if type(event_step) is not int or not 0 <= event_step <= step:
                    raise ValueError(f"invalid canonical trajectory event step at record {index}")
                if type(event_id) is not str or not event_id or event_id in event_ids:
                    raise ValueError(f"missing or duplicate canonical trajectory event ID at record {index}")
                if type(payload) is not dict or (source is not None and type(source) is not str):
                    raise ValueError(f"invalid canonical trajectory event payload at record {index}")
                if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
                    raise ValueError(f"invalid canonical trajectory event timestamp at record {index}")
                event_ids.add(event_id)
                if event_id.startswith("evt-") and event_id.rsplit("-", 1)[-1].isdigit():
                    event_counter = max(event_counter, int(event_id.rsplit("-", 1)[-1]))
                events.append(CognitiveEvent(kind, event_step, event_id, payload, source, float(timestamp)))
            raw_receipt = raw["receipt"]
            receipt = None
            if raw_receipt is not None:
                if type(raw_receipt) is not dict or set(raw_receipt) != receipt_fields:
                    raise ValueError(f"invalid canonical trajectory receipt at record {index}")
                try:
                    receipt = TransitionReceipt(**raw_receipt)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid canonical trajectory receipt at record {index}") from exc
                digest_fields = (receipt.source_digest, receipt.target_digest, receipt.proposal_digest)
                if (
                    type(receipt.action_id) is not str or not receipt.action_id
                    or type(receipt.reason) is not str
                    or type(receipt.committed) is not bool
                    or type(receipt.step) is not int or receipt.step != step
                    or type(receipt.timestamp) not in (int, float) or not math.isfinite(receipt.timestamp)
                    or any(type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value) for value in digest_fields)
                    or receipt.target_digest != digest
                ):
                    raise ValueError(f"invalid canonical trajectory receipt data at record {index}")
                if previous_digest is not None:
                    if receipt.source_digest != previous_digest:
                        raise ValueError(f"canonical trajectory receipt source mismatch at record {index}")
                    if receipt.committed and step != previous_step + 1:
                        raise ValueError(f"canonical trajectory committed step mismatch at record {index}")
                    if not receipt.committed and (step != previous_step or receipt.target_digest != receipt.source_digest):
                        raise ValueError(f"canonical trajectory rejected receipt changed state at record {index}")
            records.append(TrajectoryRecord(step, digest, receipt, tuple(events)))
            previous_step, previous_digest = step, digest

        trajectory = CognitiveTrajectory.from_records(records)
        current_state = self._transaction_engine.state
        if trajectory.latest.step != current_state.step or trajectory.latest.state_digest != state_digest(current_state):
            raise ValueError("canonical trajectory head does not match restored state")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("cannot restore trajectory while a CCE transition is active")
        try:
            with self._pending_lock:
                if self._pending or self._recovery_required:
                    raise PendingIntakeError("cannot restore trajectory with pending or uncertain CCE intake")
                self._transaction_engine.trajectory = trajectory
                self._async_transaction_engine.trajectory = trajectory
                self._transaction_engine._event_counter = event_counter
                self._async_transaction_engine._event_counter = event_counter
                self._sync_engine_views(current_state)
        finally:
            self._operation_lock.release()

    @property
    def engine(self) -> CCESchedulerView:
        """Read-only scheduler controls; state replacement remains runtime-owned."""
        return self._scheduler_view

    @property
    def sync_event_count(self) -> int:
        return self._transaction_engine._event_counter

    @property
    def async_event_count(self) -> int:
        return self._async_transaction_engine._event_counter

    def set_provenance_window(self, window: int) -> None:
        if window < 0:
            raise ValueError("provenance window must be non-negative")
        self._transaction_engine.validator.provenance_window = int(window)
        self._async_transaction_engine.validator.provenance_window = int(window)

    @contextmanager
    def checkpoint_guard(self):
        """Hold the canonical commit and intake gates for one coordinated checkpoint."""
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError("canonical CCE writer is active; checkpoint must wait")
        try:
            if not self._pending_lock.acquire(blocking=False):
                raise RuntimeError("canonical CCE intake is active; checkpoint must wait")
            try:
                if (
                    self._pending
                    or self._recovery_required
                    or self.pending_intake_ids
                    or self.uncertain_intake_ids
                    or self.inflight_intake_ids
                ):
                    raise RuntimeError("canonical CCE has pending or uncertain intake")
                yield self._transaction_engine.state, self.trajectory
            finally:
                self._pending_lock.release()
        finally:
            self._operation_lock.release()

    @property
    def pending_count(self) -> int:
        with self._pending_lock:
            return len(self._pending)

    @property
    def durable_intake_enabled(self) -> bool:
        return self._intake_journal is not None

    @property
    def pending_intake_ids(self) -> tuple[str, ...]:
        if self._intake_journal is None:
            return ()
        return tuple(intake_id for intake_id, _payload in self._intake_journal.pending())

    @property
    def inflight_intake_ids(self) -> tuple[str, ...]:
        return self._intake_journal.inflight_ids if self._intake_journal is not None else ()

    @property
    def uncertain_intake_ids(self) -> tuple[str, ...]:
        return self._intake_journal.uncertain_ids if self._intake_journal is not None else ()

    @property
    def trajectory_processed_intake_ids(self) -> tuple[str, ...]:
        return self._intake_journal.trajectory_processed_ids if self._intake_journal is not None else ()

    def intake_status(self, intake_id: str) -> str | None:
        """Read an intake state without exposing the mutable journal writer."""
        return self._intake_journal.status(intake_id) if self._intake_journal is not None else None

    @property
    def recovery_required(self) -> bool:
        return self._recovery_required

    def resolve_uncertain_intake(self, intake_id: str, *, outcome: str) -> None:
        """Resolve an ambiguous durable input; retry requires explicit not_applied."""
        if self._intake_journal is None:
            raise RuntimeError("durable intake is not configured")
        if outcome not in {"applied", "not_applied"}:
            raise ValueError("outcome must be 'applied' or 'not_applied'")
        provider_outcome = None
        if self._recoverable_effects is not None:
            payload = self._intake_journal.uncertain_payload(intake_id)
            if payload["action_candidates"] and self._recoverable_effects.status(intake_id) is None:
                provider_outcome = self._recoverable_effects.lookup_outcome(intake_id)
        with self._pending_lock:
            if self._recovery_required:
                raise PendingIntakeError("restore_latest() is required before resolving intake")
            if self._intake_journal.status(intake_id) != "uncertain":
                raise ValueError(f"intake {intake_id!r} is not uncertain")
            if outcome == "not_applied" and len(self._pending) >= self.max_pending:
                raise OverflowError("CCE intake queue is full")
            if self._recoverable_effects is not None:
                status = self._recoverable_effects.status(intake_id) or provider_outcome
                if status is not None and status != outcome:
                    raise EffectUncertain("reconcile the provider outcome before resolving intake")
            try:
                self._intake_journal.resolve_uncertain(intake_id, outcome=outcome)
                if outcome == "not_applied":
                    recovered = next(
                        ((key, payload) for key, payload in self._intake_journal.pending() if key == intake_id),
                        None,
                    )
                    if recovered is None:
                        raise RuntimeError("resolved intake was not returned to the pending journal")
                    key, payload = recovered
                    self._pending.append(PendingIntake(key, _decode_tick_input(payload)))
            except BaseException:
                self._recovery_required = True
                raise

    @property
    def transition_in_progress(self) -> bool:
        """Whether a sync, async or scheduler transition currently owns the writer gate."""
        return self._operation_lock.locked()

    def checkpoint_state(self) -> CanonicalState:
        """Return a consistent state-only checkpoint snapshot when the runtime is idle."""
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("cannot checkpoint while a CCE transition is active")
        try:
            with self._pending_lock:
                if self._recovery_required:
                    raise PendingIntakeError("restore_latest() is required before checkpointing")
                if self._pending:
                    raise RuntimeError("cannot checkpoint while CCE intake is pending")
                return self._transaction_engine.state
        finally:
            self._operation_lock.release()

    def restore_state(self, state: CanonicalState) -> CanonicalState:
        """Restore a state-only checkpoint and start a fresh in-memory trajectory.

        This operation is for external state checkpoints without a trajectory journal.
        Journal-backed runtimes must use :meth:`restore_latest` instead.
        """
        if not isinstance(state, CanonicalState):
            raise TypeError("state must be a CanonicalState")
        if self._journal is not None:
            raise RuntimeError("use restore_latest() for journal-backed runtimes")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("cannot restore while a CCE transition is active")
        try:
            with self._pending_lock:
                if self._pending:
                    raise PendingIntakeError("cannot restore while CCE intake is pending")
            trajectory = CognitiveTrajectory(state)
            self._transaction_engine.state = state
            self._transaction_engine.trajectory = trajectory
            self._transaction_engine._event_counter = 0
            self._async_transaction_engine.state = state
            self._async_transaction_engine.trajectory = trajectory
            self._async_transaction_engine._event_counter = 0
            self._sync_engine_views(state)
            return state
        finally:
            self._operation_lock.release()

    def restore_latest(self, *, allow_legacy: bool = False) -> CanonicalState | None:
        """Verify and restore state/trajectory; legacy v2 journals require explicit opt-in."""

        if self._journal is None:
            return None
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("cannot restore while a CCE transition is active")
        try:
            with self._pending_lock:
                if self._pending and self._intake_journal is None:
                    raise PendingIntakeError("cannot restore while volatile CCE intake is pending")
                if self._intake_journal is not None:
                    self._recovery_required = True
            restored, trajectory = self._journal.restore_snapshot(allow_legacy=allow_legacy)
            if restored is None or trajectory is None:
                return None
            if trajectory.latest.step != restored.step or trajectory.latest.state_digest != state_digest(restored):
                raise ValueError("replayed trajectory does not match the latest canonical state snapshot")
            event_counter = 0
            for event in trajectory.events():
                if event.event_id.startswith("evt-"):
                    suffix = event.event_id.rsplit("-", 1)[-1]
                    if suffix.isdigit():
                        event_counter = max(event_counter, int(suffix))
            self._transaction_engine.state = restored
            self._transaction_engine.trajectory = trajectory
            self._transaction_engine._event_counter = event_counter
            self._async_transaction_engine.state = restored
            self._async_transaction_engine.trajectory = trajectory
            self._async_transaction_engine._event_counter = event_counter
            self._sync_engine_views(restored)
            if self._intake_journal is not None:
                processed_ids: set[str] = set()
                for event in trajectory.events():
                    if event.kind not in (EventKind.STATE_COMMIT, EventKind.ROLLBACK):
                        continue
                    if not isinstance(event.payload, Mapping):
                        continue
                    intake_id = event.payload.get("intake_id")
                    if isinstance(intake_id, str):
                        if intake_id in processed_ids:
                            raise ValueError(f"duplicate durable intake ID in CCE trajectory: {intake_id}")
                        processed_ids.add(intake_id)
                intake_valid, intake_reason = self._intake_journal.verify()
                if not intake_valid:
                    raise ValueError(f"intake journal verification failed: {intake_reason}")
                retained_intake_ids = set(self._intake_journal.intake_ids)
                orphaned_receipts = processed_ids - retained_intake_ids
                if orphaned_receipts:
                    raise ValueError(
                        "verified CCE trajectory contains intake IDs missing from the intake journal: "
                        + ", ".join(sorted(orphaned_receipts))
                    )
                missing_receipts = set(self._intake_journal.trajectory_processed_ids) - processed_ids
                if missing_receipts:
                    raise ValueError(
                        "intake journal contains processed IDs missing from the verified CCE trajectory: "
                        + ", ".join(sorted(missing_receipts))
                    )
                self._intake_journal.reconcile(processed_ids)
                recovered_pending = self._intake_journal.pending()
                if len(recovered_pending) > self.max_pending:
                    raise OverflowError("recovered durable intake exceeds max_pending")
                with self._pending_lock:
                    self._pending = deque(
                        PendingIntake(intake_id, _decode_tick_input(payload))
                        for intake_id, payload in recovered_pending
                    )
                    self._recovery_required = False
            return restored
        finally:
            self._operation_lock.release()
            if self._start_after_recovery and not self._recovery_required:
                self._start_after_recovery = False
                self.start()

    def submit(self, tick: TickInput) -> str | None:
        """Queue an input; durable mode fsyncs acceptance before returning its ID."""
        if not isinstance(tick, TickInput):
            raise TypeError("tick must be a TickInput")
        payload = _encode_tick_input(tick) if self._intake_journal is not None else None
        if payload is not None:
            tick = _decode_tick_input(payload)
        with self._pending_lock:
            if self._recovery_required:
                raise PendingIntakeError("restore_latest() is required before accepting new durable intake")
            if len(self._pending) >= self.max_pending:
                raise OverflowError("CCE intake queue is full")
            intake_id = None
            if self._intake_journal is not None:
                try:
                    intake_id = self._intake_journal.accept(payload)
                except BaseException:
                    self._recovery_required = True
                    raise
            self._pending.append(PendingIntake(intake_id, tick))
            return intake_id

    def _run_sync_item(
        self,
        item: PendingIntake | None,
        *,
        update_scheduler: bool,
    ) -> CognitiveTransaction:
        if item is None:
            result = self._transaction_engine.tick()
        else:
            tick_input = item.tick
            result = self._transaction_engine.tick(
                observation=tick_input.observation,
                semantic_update=tick_input.semantic_update,
                soft_updates=tick_input.soft_updates,
                cognitive_update=tick_input.cognitive_update,
                action_candidates=tick_input.action_candidates,
                action_id=tick_input.action_id,
                reason=tick_input.reason,
                provenance_source=tick_input.provenance_source,
                evidence_id=tick_input.evidence_id,
                metadata=_metadata_with_intake_id(item),
            )
        state = self._transaction_engine.state
        self._sync_engine_views(state, update_scheduler=update_scheduler)
        if result is not None and self._journal is not None:
            self._journal.append(self._transaction_engine.trajectory.latest, state=state)
            if item is not None and item.intake_id is not None:
                self._intake_journal.mark_processed(item.intake_id, detail="CCE trajectory record appended")
        return result

    def _execute_sync_tick(
        self,
        tick: TickInput | None,
        *,
        update_scheduler: bool,
    ) -> CognitiveTransaction:
        if self._recovery_required:
            raise PendingIntakeError("restore_latest() is required before CCE transitions")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("a CCE transition is already active")
        try:
            item = self._take_pending(tick)
            return self._run_sync_item(item, update_scheduler=update_scheduler)
        except BaseException:
            if self._intake_journal is not None:
                self._recovery_required = True
            raise
        finally:
            self._operation_lock.release()

    def submit_and_tick(self, tick: TickInput) -> tuple[str, CognitiveTransaction]:
        """Accept, claim and execute one durable input atomically against the CCE writer gate."""
        if self._intake_journal is None:
            raise RuntimeError("submit_and_tick requires a durable intake journal")
        if not isinstance(tick, TickInput):
            raise TypeError("tick must be a TickInput")
        payload = _encode_tick_input(tick)
        tick = _decode_tick_input(payload)
        if self._recovery_required:
            raise PendingIntakeError("restore_latest() is required before CCE transitions")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("a CCE transition is already active")
        try:
            with self._pending_lock:
                if self._recovery_required:
                    raise PendingIntakeError("restore_latest() is required before CCE transitions")
                if self._pending or self._intake_journal.pending():
                    raise PendingIntakeError("strict durable transition requires an empty intake queue")
                try:
                    intake_id = self._intake_journal.accept(payload)
                except BaseException:
                    self._recovery_required = True
                    raise
                try:
                    self._intake_journal.claim(intake_id)
                except BaseException:
                    if self._intake_journal.status(intake_id) == "accepted":
                        self._pending.append(PendingIntake(intake_id, tick))
                    self._recovery_required = True
                    raise
            try:
                result = self._run_sync_item(PendingIntake(intake_id, tick), update_scheduler=True)
            except BaseException:
                self._recovery_required = True
                raise
            return intake_id, result
        finally:
            self._operation_lock.release()

    async def submit_and_tick_async(
        self,
        tick: TickInput,
        *,
        executor=None,
    ) -> tuple[str, CognitiveTransaction]:
        """Accept, claim and execute one durable input under the canonical writer gate."""
        if self._intake_journal is None:
            raise RuntimeError("submit_and_tick_async requires a durable intake journal")
        if self._recoverable_effects is not None and executor is not None:
            raise ValueError("provide executor or effect_executor, not both")
        if not isinstance(tick, TickInput):
            raise TypeError("tick must be a TickInput")
        payload = _encode_tick_input(tick)
        tick = _decode_tick_input(payload)
        if self._recovery_required:
            raise PendingIntakeError("restore_latest() is required before CCE transitions")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("a CCE transition is already active")
        try:
            with self._pending_lock:
                if self._recovery_required:
                    raise PendingIntakeError("restore_latest() is required before CCE transitions")
                if self._pending or self._intake_journal.pending():
                    raise PendingIntakeError("strict durable transition requires an empty intake queue")
                try:
                    intake_id = self._intake_journal.accept(payload)
                except BaseException:
                    self._recovery_required = True
                    raise
                try:
                    self._intake_journal.claim(intake_id)
                except BaseException:
                    if self._intake_journal.status(intake_id) == "accepted":
                        self._pending.append(PendingIntake(intake_id, tick))
                    self._recovery_required = True
                    raise
            try:
                result = await self._async_transaction_engine.tick_async(
                    observation=tick.observation,
                    semantic_update=tick.semantic_update,
                    soft_updates=tick.soft_updates,
                    cognitive_update=tick.cognitive_update,
                    action_candidates=tick.action_candidates,
                    action_id=tick.action_id,
                    reason=tick.reason,
                    provenance_source=tick.provenance_source,
                    evidence_id=tick.evidence_id,
                    metadata=_metadata_with_intake_id(PendingIntake(intake_id, tick)),
                    executor=executor,
                )
                state = self._async_transaction_engine.state
                self._transaction_engine.state = state
                self._sync_engine_views(state, source="async")
                if self._journal is not None:
                    self._journal.append(self._transaction_engine.trajectory.latest, state=state)
                    self._intake_journal.mark_processed(intake_id, detail="CCE trajectory record appended")
                return intake_id, result
            except BaseException:
                self._recovery_required = True
                raise
        finally:
            self._operation_lock.release()

    def tick(self, tick: TickInput | None = None) -> CognitiveTransaction:
        if tick is not None and self._intake_journal is not None:
            return self.submit_and_tick(tick)[1]
        return self._execute_sync_tick(tick, update_scheduler=True)

    async def tick_async(
        self,
        tick: TickInput | None = None,
        *,
        executor: Callable | None = None,
    ):
        if self._recoverable_effects is not None and executor is not None:
            raise ValueError("provide executor or effect_executor, not both")
        if tick is not None and self._intake_journal is not None:
            _intake_id, result = await self.submit_and_tick_async(tick, executor=executor)
            return result
        if self._recovery_required:
            raise PendingIntakeError("restore_latest() is required before CCE transitions")
        if not self._operation_lock.acquire(blocking=False):
            raise ConcurrentTransitionError("a CCE transition is already active")
        try:
            item = self._take_pending(tick) or PendingIntake(None, TickInput())
            tick_input = item.tick
            result = await self._async_transaction_engine.tick_async(
                observation=tick_input.observation,
                semantic_update=tick_input.semantic_update,
                soft_updates=tick_input.soft_updates,
                cognitive_update=tick_input.cognitive_update,
                action_candidates=tick_input.action_candidates,
                action_id=tick_input.action_id,
                reason=tick_input.reason,
                provenance_source=tick_input.provenance_source,
                evidence_id=tick_input.evidence_id,
                metadata=_metadata_with_intake_id(item),
                executor=executor,
            )
            state = self._async_transaction_engine.state
            self._transaction_engine.state = state
            self._sync_engine_views(state, source="async")
            if self._journal is not None:
                self._journal.append(self._transaction_engine.trajectory.latest, state=state)
                if item.intake_id is not None:
                    self._intake_journal.mark_processed(item.intake_id, detail="CCE trajectory record appended")
            return result
        except BaseException:
            if self._intake_journal is not None:
                self._recovery_required = True
            raise
        finally:
            self._operation_lock.release()

    def _step(self, _state):
        try:
            tick = (
                self._tick_input_provider(self.state)
                if self._tick_input_provider is not None and self.pending_count == 0
                else None
            )
            if tick is not None:
                try:
                    self.submit(tick)
                except OverflowError:
                    # Concurrent intake filled the bounded queue; process queued work.
                    pass
            if self.pending_count == 0:
                # An idle heartbeat is not a cognitive transition and must not
                # append a no-op record to the durable trajectory journal.
                return self.state
            # Drain one queued input in FIFO order. The enclosing scheduler commits
            # its own snapshot after this callback, so avoid a self-version update.
            self._execute_sync_tick(None, update_scheduler=False)
        except ConcurrentTransitionError:
            # A manual/async transition already owns the writer. Skip this heartbeat;
            # queued intake remains available for the next scheduler pass.
            pass
        return self.state

    def start(self):
        with self._pending_lock:
            if self._recovery_required:
                raise PendingIntakeError("restore_latest() is required before starting the CCE scheduler")
            return self._scheduler.start()

    def stop(self, timeout=None):
        return self._scheduler.stop(timeout=timeout)

    def set_enabled(self, enabled):
        with self._pending_lock:
            if enabled and self._recovery_required:
                raise PendingIntakeError("restore_latest() is required before enabling the CCE scheduler")
            self._scheduler.set_enabled(enabled)

    def status(self) -> CCEStatus:
        return self._scheduler.status()


__all__ = ["CanonicalCCERuntime", "CCESchedulerView", "TrajectorySnapshot", "ConcurrentTransitionError", "PendingIntakeError", "TickInput"]
