"""UnifiedCognitiveRuntime running on the governance kernel (milestone R1).

Memory and observations enter through the reference monitor, so another owner's
content reaches the model only with consent. What the model concludes is
recorded as ``inferred`` and owned by everyone whose data was in context. Tools
are authorized and run by the monitor. Cognition itself is unchanged.

The runtime's working state is a private cache of admitted content. When shared
memory is revoked, it and the conclusions recorded from it are removed from the
cache before the next cycle. Goals and needs are not, and the session's lineage
keeps the former owner's veto on later records: open a new session to shed it.
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from os import PathLike
from typing import TYPE_CHECKING, Any, Callable

from nsa.algebra import IntegrityLabel
from nsa.cognition.geometry import GeometricCognitiveSubstrate, GeometricMatch
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveModel
from nsa.enforcement import PolicyEngine
from nsa.governance import AccessDenied, IdentityRegistry, ReferenceMonitor, Session, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.past_events import describe
from nsa.runtime.state_contracts import MemoryRecord
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeState,
    CognitiveRuntimeStep,
    UnifiedCognitiveRuntime,
)

if TYPE_CHECKING:
    from nsa.runtime.persistent_cognition import CheckpointWriter, PersistentGoalCheckpoint


_CONTENT = ("memory", "beliefs", "predictions", "observations", "goals", "information_needs", "last_action_result",
            "latent", "trends", "pending_appraisals", "pending_retrieval", "past_events")
_CONTROLLER_FIELDS = frozenset({
    "persistent", "persistent_goal_id", "persistent_cycle", "previous_error",
    "progress_assessment", "strategy_recommendation",
})


def _arguments(action: ActionCandidate) -> Mapping[str, Any]:
    payload = action.payload
    return payload if isinstance(payload, Mapping) else ({} if payload is None else {"payload": payload})


class _Authorizer:
    def __init__(self, monitor: ReferenceMonitor, session: Session) -> None:
        self.monitor, self.session = monitor, session

    def authorize(self, state: CognitiveRuntimeState, action: ActionCandidate) -> bool:
        return self.monitor.authorize(self.session, action.action_id, _arguments(action))


class _Executor:
    def __init__(self, monitor: ReferenceMonitor, session: Session) -> None:
        self.monitor, self.session = monitor, session

    async def execute(self, action: ActionCandidate) -> Any:
        result = self.monitor.execute(self.session, action.action_id, _arguments(action))
        return await result if inspect.isawaitable(result) else result


class GovernedCognitiveRuntime:
    """One principal's cognitive loop. Takes the runtime's options except the
    authorizer, executor and audit log, which the kernel owns. An initial state
    may carry counters and performance history, not content."""

    @classmethod
    def local(
        cls, model: CognitiveModel, *, principal: str = "local", policy: NSAPolicy | None = None,
        **options: Any,
    ) -> GovernedCognitiveRuntime:
        """Create a private, in-memory, single-user runtime with no tool grants.

        For multiple principals, pass a shared monitor and authenticated session
        to the constructor instead. A local name is not remote authentication.
        """
        registry = IdentityRegistry()
        monitor = ReferenceMonitor(registry, PolicyEngine(policy if policy is not None else NSAPolicy()))
        return cls(monitor, local_session(registry, principal), model, **options)

    def __init__(self, monitor: ReferenceMonitor, session: Session, model: CognitiveModel, **options: Any) -> None:
        start = options.get("initial_state")
        if start is not None and any(getattr(start, name) for name in _CONTENT):
            raise TypeError("content must enter through add_memory, add_observation or share_in")
        self._initialize(monitor, session, model, options)

    def _initialize(self, monitor: ReferenceMonitor, session: Session, model: CognitiveModel,
                    options: dict[str, Any]) -> None:
        owned = {"authorizer", "executor", "audit"} & options.keys()
        if owned:
            raise TypeError(f"the kernel provides {sorted(owned)}")
        geometry_embedder = options.pop("geometry_embedder", None)
        geometry_metric = options.pop("geometry_metric", "cosine")
        self._controls = options.pop("working_memory_controls", False)
        if type(self._controls) is not bool:
            raise TypeError("working_memory_controls must be a bool")
        if self._controls:
            if geometry_embedder is not None:
                raise ValueError("working memory controls do not support geometry")
            monitor.local_snapshot(session)
        self.monitor, self.session = monitor, session
        self.memory_domain = monitor.create_domain(session, "memory", "cognition")
        self.observation_domain = monitor.create_domain(session, "operational", "observations")
        self.knowledge_domain = monitor.create_domain(session, "knowledge", "conclusions")
        self.geometry_domain = (
            monitor.create_domain(session, "operational", "geometric-cognition")
            if geometry_embedder is not None else None
        )
        self.geometry = (
            GeometricCognitiveSubstrate(geometry_embedder, metric=geometry_metric)
            if geometry_embedder is not None else None
        )
        self._runtime = UnifiedCognitiveRuntime(
            model, authorizer=_Authorizer(monitor, session), executor=_Executor(monitor, session),
            audit=monitor.audit, **options,
        )
        self.record_ids: list[str] = []  # everything written, oldest first
        # What has been admitted to the model: record id -> (kind of content, content).
        self._context: dict[str, tuple[str, Any]] = {}
        self._shared: dict[str, str] = {}  # kernel record -> memory id

    def checkpoint_writer(
        self,
        path: str | PathLike[str],
        *,
        extension: Callable[[PersistentGoalCheckpoint, CognitiveRuntimeState], dict] | None = None,
    ) -> CheckpointWriter:
        """Return a synchronous writer for a serialized, private local runner."""
        from nsa.runtime.goal_store import GoalStore

        store = GoalStore(path)

        def write(checkpoint: PersistentGoalCheckpoint, state: CognitiveRuntimeState) -> None:
            if self.geometry is not None or self._shared:
                raise ValueError("local checkpoints do not support geometry or sharing")
            if state != self.state:
                raise ValueError("checkpoint state or revision does not match runtime")
            snapshot = self.monitor.local_snapshot(self.session)
            if checkpoint.principal_id != snapshot["owner"]:
                raise ValueError("checkpoint principal does not match owner")
            _validate_records(snapshot, self.record_ids, self._context, state, self._controls)
            governance = {
                "monitor": snapshot, "owner": snapshot["owner"], "revision": state.revision,
                "goal": checkpoint.goal, "record_ids": self.record_ids, "context": self._context,
                **({"working_memory_controls": True} if self._controls else {}),
            }
            if extension is not None:
                integrated = extension(checkpoint, state)
                if type(integrated) is not dict:
                    raise ValueError("checkpoint extension must return a dictionary")
                governance["integrated"] = integrated
            store.save(checkpoint, state, governance=governance)

        return write

    @classmethod
    def restore_local(
        cls, path: str | PathLike[str], model: CognitiveModel, *, principal: str = "local",
        policy: NSAPolicy | None = None, allow_integrated_checkpoint: bool = False,
        **options: Any,
    ) -> tuple[GovernedCognitiveRuntime, PersistentGoalCheckpoint]:
        """Restore trusted local data without replaying actions or restoring authority."""
        from nsa.runtime.goal_store import GoalStore

        if "initial_state" in options:
            raise TypeError("restore supplies initial_state")
        if options.get("geometry_embedder") is not None:
            raise ValueError("geometry recovery is unsupported")
        checkpoint, state, data = GoalStore(path).load()
        if checkpoint.status == "running":
            raise ValueError("running checkpoint: uncertain in-flight effects require manual intervention")
        controlled = data is not None and data.get("working_memory_controls") is True
        if controlled:
            data.pop("working_memory_controls")
        integrated = data.pop("integrated", None) if data is not None else None
        if integrated is not None and (not allow_integrated_checkpoint or type(integrated) is not dict):
            raise ValueError("integrated checkpoint requires IntegratedCognitiveRuntime.restore_local")
        if allow_integrated_checkpoint and integrated is None:
            raise ValueError("checkpoint does not contain an integrated runtime manifest")
        if data is None or data.keys() != {"monitor", "owner", "revision", "goal", "record_ids", "context"}:
            raise ValueError("invalid governance checkpoint")
        if options.setdefault("working_memory_controls", controlled) is not controlled:
            raise ValueError("working memory controls must match checkpoint")
        if data["owner"] != principal or checkpoint.principal_id != principal:
            raise AccessDenied("checkpoint owner mismatch")
        if (type(data["revision"]) is not int or data["revision"] != state.revision
                or data["goal"] != checkpoint.goal):
            raise ValueError("governance revision or goal mismatch")
        monitor, session = ReferenceMonitor.from_local_snapshot(
            data["monitor"], principal=principal, policy=PolicyEngine(policy if policy is not None else NSAPolicy()),
        )
        _validate_records(data["monitor"], data["record_ids"], data["context"], state, controlled)
        runtime = cls.__new__(cls)
        runtime._initialize(monitor, session, model, dict(options, initial_state=state))
        runtime.record_ids = data["record_ids"]
        runtime._context = data["context"]
        runtime._integrated_checkpoint_metadata = integrated
        return runtime, checkpoint

    @property
    def state(self) -> CognitiveRuntimeState:
        return self._runtime.state

    def _write(self, domain: str, value: Any, kind: str, parents: Sequence[str] = (),
               integrity: IntegrityLabel | None = None) -> str:
        record = self.monitor.write(self.session, domain, value, kind=kind, parents=parents, integrity=integrity)
        self.record_ids.append(record)
        return record

    def _index_geometry(self, record_id: str, text: str, *, confidence: float = 1.0) -> None:
        if self.geometry is None or self.geometry_domain is None:
            return
        point = self.geometry.add(record_id, text, source_id=record_id, confidence=confidence)
        try:
            self._write(self.geometry_domain, {
                "record_id": record_id, "vector": point.vector, "metric": self.geometry.metric,
            }, "derived", parents=(record_id,))
        except Exception:
            self.geometry.remove_source(record_id)
            raise

    def geometric_recall(self, query: str, *, top_k: int = 5) -> tuple[GeometricMatch, ...]:
        """Retrieve geometrically related admitted records, rechecking live consent."""
        if self.geometry is None:
            raise RuntimeError("geometric cognition is disabled; supply geometry_embedder")
        matches = self.geometry.query(query, top_k=max(top_k, self.geometry.size))
        readable = []
        for match in matches:
            if self._readable(match.source_id):
                readable.append(match)
            else:
                self.geometry.remove_source(match.source_id)
        return tuple(readable[:top_k])

    @property
    def geometric_trajectory(self):
        """Recent consent-valid trajectory, or None when disabled/empty."""
        if self.geometry is None:
            return None
        for source_id in tuple(self._context):
            if not self._readable(source_id):
                self.geometry.remove_source(source_id)
        return self.geometry.trajectory()

    async def add_memory(self, record: MemoryRecord, *, integrity: IntegrityLabel | None = None) -> str:
        """Own memory; returns the kernel record id, which others can be granted."""
        if self._controls:
            self._private_memory()
            if any(field in ("memory_ids", "inactive_memory_ids") and key == record.record_id
                   for field, key in self._context.values()):
                raise ValueError("memory id already admitted")
        record_id = self._write(self.memory_domain, record, "original", integrity=integrity)
        self._index_geometry(record_id, record.content, confidence=record.confidence)
        await self._runtime._append_memory(record)
        self._context[record_id] = ("memory_ids", record.record_id)
        if self._controls:
            self._sync_active_memory()
        return record_id

    def _private_memory(self) -> tuple[MemoryRecord, ...]:
        if not self._controls:
            raise RuntimeError("working memory controls are disabled")
        self.monitor.local_snapshot(self.session)
        return self.state.memory

    def _sync_active_memory(self) -> None:
        active = {item.record_id for item in self.state.memory}
        for source, (field, key) in self._context.items():
            if field == "memory_ids" and key not in active:
                self._context[source] = ("inactive_memory_ids", key)

    async def forget_memory(self, memory_ids: Sequence[str]) -> tuple[str, ...]:
        """Retire active MemoryRecord IDs from recall only. Serialize with other runtime calls."""
        records = self._private_memory()
        if isinstance(memory_ids, (str, bytes)):
            raise TypeError("expected a sequence of memory ids")
        requested = set(memory_ids)
        if requested.difference(item.record_id for item in records):
            raise ValueError("unknown or inactive memory id")
        retired = tuple(item.record_id for item in records if item.record_id in requested)
        if retired:
            await self._runtime.forget(memory_ids=retired)
            self._sync_active_memory()
        return retired

    async def consolidate_memory(self, *, keep_last: int | None = None) -> tuple[str, ...]:
        """Keep the last occurrence of exact duplicates except ID, then cap by admission order."""
        records = self._private_memory()
        if keep_last is not None and (type(keep_last) is not int or keep_last < 0):
            raise ValueError("keep_last must be a non-negative integer")
        seen = set()
        retired = []
        for item in reversed(records):
            key = replace(item, record_id="duplicate-key")
            if key in seen or (keep_last is not None and len(seen) >= keep_last):
                retired.append(item.record_id)
            else:
                seen.add(key)
        return await self.forget_memory(retired)

    async def share_in(self, record_id: str) -> None:
        """Admit another owner's memory record; raises AccessDenied without consent."""
        if self._controls:
            raise AccessDenied("working memory controls do not support sharing")
        record = self.monitor.read(self.session, record_id)
        if isinstance(record, MemoryRecord):
            self._index_geometry(record_id, record.content, confidence=record.confidence)
        await self._runtime._append_memory(record)
        self._context[record_id] = ("memory_ids", record.record_id)
        self._shared[record_id] = record.record_id

    async def add_observation(self, observation: Any, *, kind: str = "user-provided",
                              integrity: IntegrityLabel | None = None) -> str:
        """Pass ``integrity=IntegrityLabel.UNTRUSTED`` for anything from outside."""
        record_id = self._write(self.observation_domain, observation, kind, integrity=integrity)
        if isinstance(observation, str) and observation.strip():
            self._index_geometry(record_id, observation)
            if self.geometry is not None:
                self.geometry.observe(record_id, observation)
        await self._runtime._append_observation(observation)
        self._context[record_id] = ("observations", observation)
        return record_id

    def _readable(self, record_id: str) -> bool:
        return self.monitor.can_read(self.session, record_id)

    async def _drop_revoked(self) -> None:
        """When shared memory is withdrawn, forget it and all that derived from it."""
        if all(self._readable(record_id) for record_id in self._shared):
            return
        gone: dict[str, list[Any]] = {}
        for record_id in [r for r in self._context if not self._readable(r)]:
            field, content = self._context.pop(record_id)
            self._shared.pop(record_id, None)
            if self.geometry is not None:
                self.geometry.remove_source(record_id)
            gone.setdefault(field, []).append(content)
        await self._runtime.forget(**gone)

    def _conclude(self, domain: str, field: str, content: Any, value: Any, kind: str, parents: tuple[str, ...]) -> None:
        record_id = self._write(domain, value, kind, parents)
        # After a revoke the session's lineage can make its own new records
        # unreadable; those cannot be cited as parents.
        if self._readable(record_id):
            self._context[record_id] = (field, content)

    async def step(
        self, task: str | None = None, *, observations: Sequence[Any] = (),
        context_metadata: Mapping[str, Any] | None = None,
    ) -> CognitiveRuntimeStep:
        runtime_context = dict(context_metadata or {})
        if not _CONTROLLER_FIELDS.issuperset(runtime_context):
            raise ValueError("governed context accepts only persistent controller metadata")
        await self._drop_revoked()
        for observation in observations:
            await self.add_observation(observation)
        if self.geometry is not None:
            geometric_items = []
            active_task = task or self.state.active_task
            if active_task:
                memory_by_id = {item.record_id: item for item in self.state.memory}
                for match in self.geometric_recall(active_task, top_k=5):
                    admitted = self._context.get(match.source_id)
                    if admitted is None or admitted[0] != "memory_ids":
                        continue
                    record = memory_by_id.get(admitted[1])
                    if record is None:
                        continue
                    geometric_items.append({
                        "record_id": record.record_id,
                        "content": record.content,
                        "source": record.source,
                        "confidence": record.confidence,
                        "validation": record.validation.value,
                        "similarity": match.score,
                    })
            trajectory = self.geometric_trajectory
            runtime_context["geometric"] = {
                "metric": self.geometry.metric,
                "memory": tuple(geometric_items),
                "trajectory": asdict(trajectory) if trajectory is not None else None,
            }
        step = await self._runtime.step(task, context_metadata=runtime_context)
        # Over-approximate lineage: a conclusion derives from everything admitted.
        context = tuple(self._context)
        if step.supported is not False:
            for belief in step.proposal.belief_updates:
                self._conclude(self.knowledge_domain, "beliefs", dict(belief), dict(belief), "inferred", context)
            for prediction in step.proposal.predictions:
                self._conclude(self.knowledge_domain, "predictions", prediction, asdict(prediction),
                               "inferred", context)
        if step.action_executed:
            self._conclude(self.observation_domain, "observations", step.action_result, step.action_result,
                           "retrieved", context)
        return step

    async def record_prediction_outcome(self, outcome: Any) -> Any:
        return await self._runtime.record_prediction_outcome(outcome)


def _validate_records(snapshot: dict, record_ids: list[str], context: dict,
                      state: CognitiveRuntimeState, controlled: bool = False) -> None:
    domains = {(row["category"], row["scope"]): row["id"] for row in snapshot["domains"]}
    if ("operational", "geometric-cognition") in domains:
        raise ValueError("geometry recovery is unsupported")
    memory = domains.get(("memory", "cognition"))
    observations = domains.get(("operational", "observations"))
    knowledge = domains.get(("knowledge", "conclusions"))
    rows = snapshot["records"]
    if (None in (memory, observations, knowledge) or type(context) is not dict
            or record_ids != [row["id"] for row in rows] or list(context) != record_ids):
        raise ValueError("inconsistent governed records")
    admitted = {field: [] for field in ("memory", "observations", "beliefs", "predictions")}
    memory_ids = set()
    for row in rows:
        entry = context[row["id"]]
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("invalid record context")
        field, content = entry
        value = row["value"]
        if field == "memory_ids" or (controlled and field == "inactive_memory_ids"):
            valid = (row["domain"] == memory and row["kind"] == "original"
                     and isinstance(value, MemoryRecord) and content == value.record_id)
            if controlled and valid:
                valid = content not in memory_ids
                memory_ids.add(content)
            if field == "memory_ids":
                admitted["memory"].append(value)
        elif field == "observations":
            valid = row["domain"] == observations and content == value
            admitted[field].append(value)
        elif field in ("beliefs", "predictions"):
            valid = row["domain"] == knowledge and row["kind"] == "inferred"
            if field == "predictions":
                valid = valid and isinstance(content, Prediction) and asdict(content) == value
            else:
                valid = valid and isinstance(content, dict) and content == value
            admitted[field].append(content)
        else:
            valid = False
        if not valid:
            raise ValueError("inconsistent governed record context")
    for field in ("memory", "beliefs", "predictions"):
        retained = getattr(state, field)
        expected = admitted[field] if controlled and field == "memory" else admitted[field][-len(retained):]
        if tuple(expected) != retained:
            raise ValueError(f"inconsistent {field} records")
    last_revision, last_index = 0, -1
    for revision, index in state.pending_retrieval:
        if (type(revision) is not int or type(index) is not int
                or not last_revision < revision <= state.revision or not last_index < index < len(state.observations)):
            raise ValueError("invalid pending retrieval position")
        last_revision, last_index = revision, index
    sources = iter(admitted["observations"])
    previous_revision = 0
    for revision, value in state.pending_appraisals:
        if type(revision) is not int or not previous_revision < revision <= state.revision:
            raise ValueError("invalid pending appraisal revision")
        if not any(source == value for source in sources):
            raise ValueError("pending appraisal lacks admitted observation")
        previous_revision = revision
    pending = iter(reversed(admitted["observations"]))
    for observation in reversed(state.observations):
        if observation == {"kind": "rejected_answer",
                           "text": "an answer was rejected because no evidence supports it"}:
            continue
        gathered = (isinstance(observation, dict) and observation.get("kind") == "information"
                    and {"question", "tool", "result"} <= observation.keys())
        if not any(observation == value or (gathered and observation["result"] == value) for value in pending):
            raise ValueError("inconsistent observation records")
    results = [row["value"] for row in rows if row["domain"] == observations and row["kind"] == "retrieved"]
    seen = {describe(value) for value in admitted["observations"]}
    last = -1
    for event in state.past_events:
        # A looked-up result that is not text is described after its question.
        if event.last <= last or not (event.text in seen or any(event.text.endswith(f": {text}") for text in seen)):
            raise ValueError("past event lacks admitted observation")
        last = event.last
    if state.last_action_result is not None and state.last_action_result not in results:
        raise ValueError("inconsistent action result")


__all__ = ["GovernedCognitiveRuntime"]
