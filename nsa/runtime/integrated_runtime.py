"""Integrated cognitive runtime joining continuous sensation to model cognition.

This is the application-facing NSA runtime: every signal is processed by its
local sensory region, bounded attention selects global broadcasts, selected
events pass through a single configured cognitive-state writer, and the
cognitive model receives full sensory evidence plus a detached state snapshot.

The neural model proposes cognition. NSA owns state transitions and action
governance. The integration does not turn model output into authority.
"""
from __future__ import annotations

import asyncio
import re
from hashlib import sha256
from time import monotonic, time
from uuid import uuid4
from contextlib import asynccontextmanager
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from nsa.algebra import IntegrityLabel
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.operating_runtime import (
    NSAOperatingRuntime,
    OperatingRuntimeStep,
)
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentRunResult, PersistentGoal, PersistentGoalCheckpoint
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.core.state_codec import decode_state, encode_state
from nsa.core.transition import state_digest
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeStep,
    UnifiedCognitiveRuntime,
)
from nsa.sensory.signals import Modality, NeuralSignal


@dataclass(frozen=True, slots=True)
class IntegratedObservation:
    """One cognitive input containing raw local evidence and global selection."""

    sensory: OperatingRuntimeStep
    cce_state: object
    regions: tuple[object, ...]
    canonical_revision: int | None = None

    def checkpoint_evidence(self) -> dict:
        """Retain sensory evidence and the canonical state revision it observed."""
        evidence = {
            "schema": "nsa.sensory-evidence.v1",
            "signals": tuple({
                "source": item.signal.source,
                "modality": item.signal.modality.value,
                "timestamp": item.signal.timestamp,
                "sequence": item.signal.sequence,
                "values": tuple(float(value) for value in item.signal.values),
                "confidence": item.signal.confidence,
                "salience": item.signal.salience,
            } for item in self.sensory.sensory.observations),
            "selected": tuple(
                (item.candidate.signal.source, item.candidate.signal.sequence, item.candidate.signal.timestamp)
                for item in self.sensory.sensory.attention if item.selected
            ),
        }
        if self.canonical_revision is not None:
            evidence["schema"] = "nsa.sensory-evidence.v2"
            evidence["canonical_revision"] = int(self.canonical_revision)
        return evidence


@dataclass(frozen=True, slots=True)
class IntegratedRuntimeRevision:
    """Revision vector for the independently-owned integrated state domains.

    These counters are intentionally not collapsed into one integer: sensory
    intake and cognitive transitions have different writers and advance at
    different rates. A future atomic checkpoint must bind this pair explicitly.
    """

    sensory: int
    cognitive: int
    canonical_cce: int = 0


@dataclass(frozen=True, slots=True)
class IntegratedRuntimeSnapshot:
    """Versioned, detached snapshot of integrated runtime state."""

    schema: str
    revision: IntegratedRuntimeRevision
    cognitive: object
    continuous: object
    regions: tuple[object, ...]
    canonical_state: object | None = None


@dataclass(frozen=True, slots=True)
class IntegratedCognitiveStep:
    """Result of one complete sensation -> state -> cognition cycle."""

    sensory: OperatingRuntimeStep
    cognition: CognitiveRuntimeStep | None


class IntegratedCognitiveRuntime:
    """Join NSA's continuous sensory substrate and provider-neutral cognition.

    Unlike running the two runtimes independently, this coordinator guarantees
    that each cognitive step sees the just-processed sensory batch, the updated
    CCE soft-state snapshot and region-local temporal state. All sensory events
    remain visible to the model as evidence; attention/CCE selection is exposed
    separately so the model can distinguish local processing from global
    broadcast. With governed cognition, only a fresh operator task requests
    a cognitive cycle. With a persistent runner, step is intake-only and
    only an explicit run_persistent call starts or resumes the operator goal.
    """

    @classmethod
    def from_canonical_cce(
        cls,
        canonical_cce,
        cognition: UnifiedCognitiveRuntime | GovernedCognitiveRuntime,
        *,
        cognitive_dimension: int,
        operating_options: dict | None = None,
        **integrated_options,
    ) -> "IntegratedCognitiveRuntime":
        """Build the integrated runtime around an existing canonical CCE owner.

        This is the preferred constructor for a unified application. It creates
        no PersistentCognitiveState shadow writer: selected sensory feedback
        is committed through the supplied CanonicalCCERuntime.
        """
        from nsa.runtime.canonical_feedback import CanonicalCognitiveFeedback

        options = dict(operating_options or {})
        if "state" in options or "canonical_feedback" in options:
            raise ValueError("operating_options cannot override the canonical state owner")
        writer = CanonicalCognitiveFeedback(canonical_cce, dimension=cognitive_dimension)
        sensory = NSAOperatingRuntime(canonical_feedback=writer, **options)
        return cls(sensory, cognition, **integrated_options)

    @classmethod
    def from_agent(
        cls,
        agent: object,
        cognition: UnifiedCognitiveRuntime | GovernedCognitiveRuntime,
        *,
        cognitive_dimension: int,
        operating_options: dict | None = None,
        **integrated_options,
    ) -> "IntegratedCognitiveRuntime":
        """Reuse an existing NSARuntime-like agent's canonical CCE owner."""
        canonical_cce = getattr(agent, "canonical_cce", None)
        if canonical_cce is None:
            raise TypeError("agent must expose a canonical_cce runtime")
        return cls.from_canonical_cce(
            canonical_cce,
            cognition,
            cognitive_dimension=cognitive_dimension,
            operating_options=operating_options,
            **integrated_options,
        )

    def __init__(
        self,
        sensory: NSAOperatingRuntime,
        cognition: UnifiedCognitiveRuntime | GovernedCognitiveRuntime,
        *,
        predictive_attention_weight: float = 0.15,
        persistent_runner: PersistentCognitionRunner | None = None,
    ) -> None:
        if persistent_runner is not None:
            if not isinstance(cognition, GovernedCognitiveRuntime):
                raise TypeError("persistent integration requires governed cognition")
            if persistent_runner.runtime is not cognition:
                raise ValueError("persistent runner must use the same governed runtime")
        if not isfinite(predictive_attention_weight) or not 0.0 <= predictive_attention_weight <= 1.0:
            raise ValueError("predictive_attention_weight must be finite and in [0, 1]")
        self.sensory = sensory
        self.cognition = cognition
        self._persistent_runner = persistent_runner
        self.predictive_attention_weight = float(predictive_attention_weight)
        self.sensory.sensory.attention.reliability_weight = self.predictive_attention_weight
        self._lock = asyncio.Lock()
        self._lifecycle_condition = asyncio.Condition()
        self._close_lock = asyncio.Lock()
        self._active_operations = 0
        self._closing = False
        self._closed = False
        # Optional application-domain payload restored from the same atomic GoalStore generation.
        self.application_checkpoint_state: dict | None = None

    @property
    def closed(self) -> bool:
        """Whether graceful shutdown has completed."""
        return self._closed

    @property
    def canonical_cce(self):
        """The shared canonical CCE owner, or None for legacy sensory mode."""
        writer = self.sensory.canonical_feedback
        return writer.runtime if writer is not None else None

    @classmethod
    def restore_local(
        cls,
        path: str,
        model,
        *,
        is_complete,
        principal: str = "local",
        policy=None,
        canonical_cce=None,
        operating_options: dict | None = None,
        runner_options: dict | None = None,
        cognition_options: dict | None = None,
        attach_persistent_runner: bool = True,
        **integrated_options,
    ) -> tuple["IntegratedCognitiveRuntime", PersistentGoalCheckpoint]:
        """Restore a coordinated local checkpoint or fail closed on partial state."""
        if "persistent_runner" in integrated_options:
            raise ValueError("restore constructs the persistent runner from the checkpoint")
        runner_options = dict(runner_options or {})
        cognition_options = dict(cognition_options or {})
        if type(attach_persistent_runner) is not bool:
            raise TypeError("attach_persistent_runner must be boolean")
        if not attach_persistent_runner and runner_options:
            raise ValueError("runner_options require attach_persistent_runner=True")
        if "allow_integrated_checkpoint" in cognition_options:
            raise ValueError("integrated checkpoint restore is controlled by this runtime")
        if {"checkpoint", "checkpoint_writer", "is_complete", "goal"} & set(runner_options):
            raise ValueError("runner_options cannot override checkpoint-owned runner fields")
        cognition, checkpoint = GovernedCognitiveRuntime.restore_local(
            path,
            model,
            principal=principal,
            policy=policy,
            allow_integrated_checkpoint=True,
            **cognition_options,
        )
        manifest = getattr(cognition, "_integrated_checkpoint_metadata", None)
        required = {
            "schema", "canonical_state", "canonical_digest", "canonical_revision",
            "trajectory_length", "trajectory_head_digest", "sensory",
            "sensory_update_count", "sensory_events_processed",
            "sensory_batches_processed", "cognitive_revision",
        }
        if (
            type(manifest) is not dict
            or not required.issubset(manifest)
            or set(manifest) - (required | {"application", "canonical_trajectory"})
        ):
            raise ValueError("invalid integrated checkpoint manifest")
        if manifest["schema"] != "nsa.integrated-runtime.checkpoint.v1":
            raise ValueError("unsupported integrated checkpoint manifest schema")

        canonical_state = decode_state(manifest["canonical_state"])
        digest = state_digest(canonical_state)
        if digest != manifest["canonical_digest"] or canonical_state.step != manifest["canonical_revision"]:
            raise ValueError("integrated checkpoint canonical state digest or revision mismatch")
        if type(manifest["trajectory_length"]) is not int or manifest["trajectory_length"] < 1:
            raise ValueError("invalid integrated checkpoint trajectory length")
        if not isinstance(manifest["trajectory_head_digest"], str):
            raise ValueError("invalid integrated checkpoint trajectory head")
        for name in (
            "sensory_update_count", "sensory_events_processed",
            "sensory_batches_processed", "cognitive_revision",
        ):
            if type(manifest[name]) is not int or manifest[name] < 0:
                raise ValueError(f"invalid integrated checkpoint {name}")
        if cognition.state.revision != manifest["cognitive_revision"]:
            raise ValueError("integrated checkpoint cognitive revision mismatch")

        if canonical_cce is None:
            if canonical_state.hard.authorizations or canonical_state.hard.license_tier:
                raise ValueError(
                    "canonical hard-state authority is not restored from checkpoints; "
                    "supply an independently re-authorized canonical CCE"
                )
            from nsa.cce import CanonicalCCERuntime
            canonical_cce = CanonicalCCERuntime(canonical_state)
            if "canonical_trajectory" in manifest:
                canonical_cce.restore_trajectory_snapshot(manifest["canonical_trajectory"])
            elif manifest["trajectory_length"] != 1:
                raise ValueError(
                    "canonical CCE trajectory journal or embedded trajectory snapshot is required "
                    "to restore multi-step history"
                )
        else:
            if canonical_cce.pending_count or canonical_cce.recovery_required or canonical_cce.uncertain_intake_ids:
                raise RuntimeError("cannot restore with pending or uncertain canonical CCE intake")
            if (
                canonical_cce.state.step != manifest["canonical_revision"]
                or state_digest(canonical_cce.state) != digest
            ):
                raise ValueError("provided canonical CCE does not match integrated checkpoint")
            trajectory = canonical_cce.trajectory
            if (
                len(trajectory.records) != manifest["trajectory_length"]
                or trajectory.latest.state_digest != manifest["trajectory_head_digest"]
            ):
                raise ValueError("provided canonical CCE trajectory does not match checkpoint")
            if (
                "canonical_trajectory" in manifest
                and canonical_cce.encode_trajectory_snapshot(trajectory) != manifest["canonical_trajectory"]
            ):
                raise ValueError("provided canonical CCE history does not match embedded checkpoint trajectory")

        sensory_manifest = manifest["sensory"]
        if type(sensory_manifest) is not dict or type(sensory_manifest.get("sensory")) is not dict:
            raise ValueError("invalid integrated sensory checkpoint")
        bridge = sensory_manifest["sensory"].get("bridge")
        if type(bridge) is not dict or type(bridge.get("dimension")) is not int:
            raise ValueError("integrated checkpoint is missing sensory cognitive dimension")
        runtime = cls.from_canonical_cce(
            canonical_cce,
            cognition,
            cognitive_dimension=bridge["dimension"],
            operating_options=operating_options,
            **integrated_options,
        )
        runtime.sensory.restore_checkpoint(sensory_manifest)
        restored_sensory = runtime.sensory.snapshot()
        if restored_sensory.update_count != manifest["sensory_update_count"]:
            raise ValueError("integrated checkpoint sensory revision mismatch")
        if runtime.sensory.sensory.events_processed != manifest["sensory_events_processed"]:
            raise ValueError("integrated checkpoint sensory event count mismatch")
        if runtime.sensory.sensory.batches_processed != manifest["sensory_batches_processed"]:
            raise ValueError("integrated checkpoint sensory batch count mismatch")

        application_state = None
        if "application" in manifest:
            import json
            application_state = manifest["application"]
            if type(application_state) is not dict or not isinstance(application_state.get("schema"), str) or not application_state["schema"].strip():
                raise ValueError("invalid integrated application checkpoint")
            try:
                application_state = json.loads(json.dumps(application_state, allow_nan=False))
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("integrated application checkpoint is not finite JSON data") from exc
        runtime.application_checkpoint_state = application_state

        if attach_persistent_runner:
            runtime.create_persistent_runner(
                checkpoint.goal,
                is_complete=is_complete,
                checkpoint_path=path,
                checkpoint=checkpoint,
                **runner_options,
            )
        return runtime, checkpoint

    def checkpoint_writer(self, path: str, *, application_snapshot=None):
        """Create one atomic GoalStore writer containing all integrated domains.

        Canonical CCE state, its trajectory head, sensory dynamics, and the
        governed cognitive/goal state are written in one GoalStore replacement.
        Pending CCE intake or concurrent state changes abort the checkpoint.
        """
        if not isinstance(self.cognition, GovernedCognitiveRuntime):
            raise TypeError("coordinated checkpoints require governed cognition")
        if application_snapshot is not None and not callable(application_snapshot):
            raise TypeError("application_snapshot must be callable")
        canonical = self.canonical_cce
        if canonical is None:
            raise RuntimeError("coordinated checkpoints require the canonical CCE writer")

        lease = {}

        def extension(checkpoint, state) -> dict:
            canonical_before = lease["state"]
            trajectory = lease["trajectory"]
            sensory_runtime = self.sensory.sensory
            sensory_events = sensory_runtime.events_processed
            sensory_batches = sensory_runtime.batches_processed
            sensory_checkpoint = self.sensory.checkpoint()
            sensory_snapshot = self.sensory.snapshot()
            canonical_after = canonical.state
            if (
                canonical.recovery_required or canonical.uncertain_intake_ids
                or canonical_before.step != canonical_after.step
            ):
                raise RuntimeError("canonical CCE changed or requires recovery during coordinated checkpoint")
            if (
                sensory_runtime.events_processed != sensory_events
                or sensory_runtime.batches_processed != sensory_batches
            ):
                raise RuntimeError("sensory state changed during coordinated checkpoint")
            if self.cognition.state.revision != state.revision:
                raise RuntimeError("cognitive workspace changed during coordinated checkpoint")
            digest = state_digest(canonical_before)
            if trajectory.latest.state_digest != digest:
                raise RuntimeError("canonical trajectory head does not match checkpoint state")
            manifest = {
                "schema": "nsa.integrated-runtime.checkpoint.v1",
                "canonical_state": encode_state(canonical_before),
                "canonical_digest": digest,
                "canonical_revision": canonical_before.step,
                "trajectory_length": len(trajectory.records),
                "trajectory_head_digest": trajectory.latest.state_digest,
                "canonical_trajectory": canonical.encode_trajectory_snapshot(trajectory),
                "sensory": sensory_checkpoint,
                "sensory_update_count": int(sensory_snapshot.update_count),
                "sensory_events_processed": sensory_events,
                "sensory_batches_processed": sensory_batches,
                "cognitive_revision": int(state.revision),
            }
            if application_snapshot is not None:
                import json
                application = application_snapshot()
                if type(application) is not dict or not isinstance(application.get("schema"), str) or not application["schema"].strip():
                    raise ValueError("application snapshot must be a versioned dictionary")
                try:
                    manifest["application"] = json.loads(json.dumps(application, allow_nan=False))
                except (TypeError, ValueError, RecursionError) as exc:
                    raise ValueError("application snapshot must contain finite JSON data") from exc
            return manifest

        base_writer = self.cognition.checkpoint_writer(path, extension=extension)

        def write(checkpoint, state) -> None:
            with canonical.checkpoint_guard() as (canonical_state, trajectory):
                lease["state"] = canonical_state
                lease["trajectory"] = trajectory
                base_writer(checkpoint, state)

        return write

    def create_persistent_runner(
        self,
        goal: PersistentGoal,
        *,
        is_complete,
        checkpoint_path: str,
        checkpoint: PersistentGoalCheckpoint | None = None,
        **runner_options,
    ) -> PersistentCognitionRunner:
        """Attach a persistent goal runner using the coordinated checkpoint writer."""
        if not isinstance(self.cognition, GovernedCognitiveRuntime):
            raise TypeError("persistent cognition requires governed cognition")
        if self._persistent_runner is not None:
            raise RuntimeError("persistent runner is already configured")
        writer = self.checkpoint_writer(checkpoint_path)
        runner = PersistentCognitionRunner(
            self.cognition,
            goal,
            is_complete=is_complete,
            checkpoint_writer=writer,
            checkpoint=checkpoint,
            **runner_options,
        )
        self._persistent_runner = runner
        return runner

    @asynccontextmanager
    async def _operation(self):
        """Keep shutdown from closing sensory resources during an active call."""
        async with self._lifecycle_condition:
            if self._closing or self._closed:
                raise RuntimeError("integrated runtime is closing or closed")
            self._active_operations += 1
        try:
            yield
        finally:
            async with self._lifecycle_condition:
                self._active_operations -= 1
                if self._active_operations == 0:
                    self._lifecycle_condition.notify_all()

    async def close(self) -> None:
        """Gracefully stop goal execution and sensory intake; safe to call twice.

        New operations are rejected immediately. An active persistent goal is
        asked to stop after its current cycle, then shutdown waits for all
        admitted operations before closing the sensory event bus.
        """
        async with self._close_lock:
            async with self._lifecycle_condition:
                if self._closed:
                    return
                self._closing = True

            if self._persistent_runner is not None:
                self._persistent_runner.request_stop()

            async with self._lifecycle_condition:
                await self._lifecycle_condition.wait_for(
                    lambda: self._active_operations == 0
                )

            try:
                await self.sensory.stop()
            finally:
                async with self._lifecycle_condition:
                    self._closed = True
                    self._lifecycle_condition.notify_all()

    aclose = close

    async def observe_text(
        self,
        observation: str,
        *,
        source: str = "sensor",
        kind: str | None = None,
    ) -> None:
        """Admit textual evidence through the shared canonical and governed owners."""
        if not isinstance(observation, str) or not observation.strip():
            raise ValueError("text observation must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("observation source must be a non-empty string")
        async with self._operation():
            async with self._lock:
                dimension = (
                    self.sensory.canonical_feedback.dimension
                    if self.sensory.canonical_feedback is not None
                    else self.sensory.state.dimension
                )
                features = [0.0] * dimension
                tokens = re.findall(r"[a-z0-9]+", observation.lower()) or [observation.lower()]
                for token in tokens:
                    digest = sha256(token.encode("utf-8")).digest()
                    index = int.from_bytes(digest[:4], "big") % dimension
                    features[index] += 1.0 if digest[4] & 1 else -1.0
                norm = sum(value * value for value in features) ** 0.5
                if norm > 1e-12:
                    features = [value / norm for value in features]
                signal = NeuralSignal(
                    source=source,
                    modality=Modality.TEXT,
                    values=tuple(features),
                    timestamp=monotonic(),
                    sequence=self.sensory.sensory.events_processed + 1,
                    confidence=0.5,
                    salience=0.5,
                )
                integrated_observation = self._observe((signal,), None)
                canonical = self.canonical_cce
                if canonical is not None:
                    from nsa.cce import ConcurrentTransitionError, TickInput

                    tick = TickInput(
                        observation={"source": source, "content": observation},
                        provenance_source=source,
                    )
                    try:
                        canonical.tick(tick)
                    except ConcurrentTransitionError:
                        canonical.submit(tick)
                evidence_kind = kind or ("inferred" if source == "thought" else "original")
                if isinstance(self.cognition, GovernedCognitiveRuntime):
                    await self.cognition.add_observation(
                        integrated_observation.checkpoint_evidence(), kind=evidence_kind,
                        integrity=IntegrityLabel.UNTRUSTED)
                    evidence = await self.cognition.add_observation(
                        observation, kind=evidence_kind, integrity=IntegrityLabel.UNTRUSTED)
                else:
                    await self.cognition.add_observation(integrated_observation.checkpoint_evidence())
                    evidence = await self.cognition.add_observation(observation)
                evidence_id = evidence if isinstance(evidence, str) else None
                await self.cognition.add_memory(MemoryRecord(
                    record_id=f"episodic:{evidence_id or uuid4().hex}",
                    kind=MemoryKind.EPISODIC,
                    content=observation,
                    source=source,
                    confidence=0.5,
                    validation=MemoryValidation.PROVISIONAL,
                    created_at=time(),
                    evidence_ids=(evidence_id,) if evidence_id else (),
                ), **({"integrity": IntegrityLabel.UNTRUSTED}
                      if isinstance(self.cognition, GovernedCognitiveRuntime) else {}))

    def lines_for(self, query: str, limit: int = 6) -> list[str]:
        """Retrieve relevant provisional or verified episodic memories."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return []
        records = MemoryRetriever(max_records=limit).retrieve(
            self.cognition.state.memory,
            [query],
            now=time(),
        )
        return [record.content for record in records]

    async def run_persistent(
        self, *, max_cycles: int, max_duration_seconds: float,
    ) -> PersistentRunResult:
        """Run the configured operator goal within the runner's cooperative budgets."""
        async with self._operation():
            return await self._run_persistent(
                max_cycles=max_cycles, max_duration_seconds=max_duration_seconds,
            )

    async def _run_persistent(
        self, *, max_cycles: int, max_duration_seconds: float,
    ) -> PersistentRunResult:
        runner = self._persistent_runner
        if runner is None:
            raise RuntimeError("no persistent runner configured")
        if runner.runtime is not self.cognition:
            raise RuntimeError("persistent runner no longer shares the governed runtime")
        if isinstance(max_cycles, bool) or isinstance(max_duration_seconds, bool):
            raise TypeError("persistent budgets must not be boolean")
        return await runner.run(max_cycles=max_cycles, max_duration_seconds=max_duration_seconds)

    async def step(
        self,
        signals: Sequence[NeuralSignal],
        *,
        task: str | None = None,
        dt: float | None = None,
        system: str | None = None,
    ) -> IntegratedCognitiveStep:
        """Process one batch. Pass only operator-supplied instructions as task."""
        async with self._operation():
            return await self._step(signals, task=task, dt=dt, system=system)

    async def _step(
        self,
        signals: Sequence[NeuralSignal],
        *,
        task: str | None = None,
        dt: float | None = None,
        system: str | None = None,
    ) -> IntegratedCognitiveStep:
        if isinstance(self.cognition, GovernedCognitiveRuntime):
            if system is not None:
                raise ValueError("governed cognition does not accept system overrides")
            if len(signals) > self.sensory.batch_size:
                raise ValueError("governed batch exceeds sensory batch_size")
            if task is not None and not task.strip():
                task = None
            if task is not None and self._persistent_runner is not None:
                raise ValueError("use run_persistent instead of a one-shot task")
        else:
            async with self._lock:
                observation = self._observe(signals, dt)
                cognitive_step = await self.cognition.step(
                    task, observations=(observation,), system=system,
                )
                return IntegratedCognitiveStep(observation.sensory, cognitive_step)

        async with self._lock:
            observation = self._observe(signals, dt)
            if signals:
                runner = self._persistent_runner
                evidence = (
                    observation.checkpoint_evidence()
                    if runner is not None and runner.checkpoint_writer is not None
                    else deepcopy(observation)
                )
                # Sensor input comes from outside, so it is never trusted.
                await self.cognition.add_observation(
                    evidence, kind="original",
                    **({"integrity": IntegrityLabel.UNTRUSTED}
                       if isinstance(self.cognition, GovernedCognitiveRuntime) else {}))
        cycle = await self.cognition.step(task) if task is not None else None
        return IntegratedCognitiveStep(observation.sensory, cycle)

    def _observe(self, signals: Sequence[NeuralSignal], dt: float | None) -> IntegratedObservation:
        self.sensory.sensory.attention.set_source_reliability(
            dict(self.cognition.state.self_model.regional_predictive_reliability)
        )
        sensory_step = self.sensory.step(signals, dt=dt)
        canonical_writer = self.sensory.canonical_feedback
        return IntegratedObservation(
            sensory=sensory_step,
            cce_state=self.sensory.snapshot(),
            regions=self.sensory.region_snapshots(),
            canonical_revision=canonical_writer.revision if canonical_writer is not None else None,
        )

    def snapshot(self):
        """Return detached snapshots from both state owners (legacy shape)."""
        return {
            "cognitive": self.cognition.state,
            "continuous": self.sensory.snapshot(),
            "regions": self.sensory.region_snapshots(),
        }

    def versioned_snapshot(self) -> IntegratedRuntimeSnapshot:
        """Return a versioned snapshot with an explicit two-domain revision.

        The revision is a vector, not a synthetic global counter. Consumers
        must compare both components and must not infer atomicity between them.
        """
        cognitive = self.cognition.state
        continuous = self.sensory.snapshot()
        canonical_writer = self.sensory.canonical_feedback
        canonical_state = canonical_writer.runtime.state if canonical_writer is not None else None
        return IntegratedRuntimeSnapshot(
            schema=("nsa.integrated-runtime.snapshot.v2" if canonical_state is not None else "nsa.integrated-runtime.snapshot.v1"),
            revision=IntegratedRuntimeRevision(
                sensory=int(continuous.update_count),
                cognitive=int(cognitive.revision),
                canonical_cce=int(canonical_state.step) if canonical_state is not None else 0,
            ),
            cognitive=cognitive,
            continuous=continuous,
            regions=self.sensory.region_snapshots(),
            canonical_state=canonical_state,
        )


__all__ = [
    "IntegratedCognitiveRuntime",
    "IntegratedCognitiveStep",
    "IntegratedObservation",
    "IntegratedRuntimeRevision",
    "IntegratedRuntimeSnapshot",
]
