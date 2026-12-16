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
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from nsa.cognition.geometry import GeometricCognitiveSubstrate, GeometricMatch
from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveModel
from nsa.governance import AccessDenied, ReferenceMonitor, Session
from nsa.runtime.state_contracts import MemoryRecord
from nsa.runtime.unified_runtime import CognitiveRuntimeState, CognitiveRuntimeStep, UnifiedCognitiveRuntime


_CONTENT = ("memory", "beliefs", "predictions", "observations", "goals", "information_needs", "last_action_result")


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

    def __init__(self, monitor: ReferenceMonitor, session: Session, model: CognitiveModel, **options: Any) -> None:
        owned = {"authorizer", "executor", "audit"} & options.keys()
        if owned:
            raise TypeError(f"the kernel provides {sorted(owned)}")
        geometry_embedder = options.pop("geometry_embedder", None)
        geometry_metric = options.pop("geometry_metric", "cosine")
        start = options.get("initial_state")
        if start is not None and any(getattr(start, name) for name in _CONTENT):
            raise TypeError("content must enter through add_memory, add_observation or share_in")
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

    @property
    def state(self) -> CognitiveRuntimeState:
        return self._runtime.state

    def _write(self, domain: str, value: Any, kind: str, parents: Sequence[str] = ()) -> str:
        record = self.monitor.write(self.session, domain, value, kind=kind, parents=parents)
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

    async def add_memory(self, record: MemoryRecord) -> str:
        """Own memory; returns the kernel record id, which others can be granted."""
        record_id = self._write(self.memory_domain, record, "original")
        self._index_geometry(record_id, record.content, confidence=record.confidence)
        await self._runtime.add_memory(record)
        self._context[record_id] = ("memory_ids", record.record_id)
        return record_id

    async def share_in(self, record_id: str) -> None:
        """Admit another owner's memory record; raises AccessDenied without consent."""
        record = self.monitor.read(self.session, record_id)
        if isinstance(record, MemoryRecord):
            self._index_geometry(record_id, record.content, confidence=record.confidence)
        await self._runtime.add_memory(record)
        self._context[record_id] = ("memory_ids", record.record_id)
        self._shared[record_id] = record.record_id

    async def add_observation(self, observation: Any, *, kind: str = "user-provided") -> str:
        record_id = self._write(self.observation_domain, observation, kind)
        if isinstance(observation, str) and observation.strip():
            self._index_geometry(record_id, observation)
            if self.geometry is not None:
                self.geometry.observe(record_id, observation)
        await self._runtime.add_observation(observation)
        self._context[record_id] = ("observations", observation)
        return record_id

    def _readable(self, record_id: str) -> bool:
        try:
            self.monitor.provenance(self.session, record_id)
        except AccessDenied:
            return False
        return True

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

    async def step(self, task: str | None = None, *, observations: Sequence[Any] = ()) -> CognitiveRuntimeStep:
        await self._drop_revoked()
        for observation in observations:
            await self.add_observation(observation)
        runtime_context: dict[str, Any] = {}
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


__all__ = ["GovernedCognitiveRuntime"]
