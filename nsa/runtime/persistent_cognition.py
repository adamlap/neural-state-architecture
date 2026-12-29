"""Persistent goal-directed cognition over NSA's existing unified runtime.

The runner owns task continuity, retry policy, bounded execution and checkpoint
coordination. UnifiedCognitiveRuntime remains the sole cognitive transition
owner; its authorizer/executor remain the only path to external effects.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, replace
from math import isfinite
from time import time
from typing import Any, Callable

from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeState, CognitiveRuntimeStep, UnifiedCognitiveRuntime,
)
from nsa.runtime.persistent_progress import (
    PersistentProgressMonitor, ProgressAssessment, ProgressMonitorSnapshot, ProgressSignal,
)
from nsa.runtime.persistent_strategy import (
    GeometricStrategySelector, StrategyRecommendation, StrategySelectorSnapshot,
    encode_runtime_context,
)


@dataclass(frozen=True, slots=True)
class PersistentGoal:
    """Stable objective and identity for a long-running cognitive task."""
    goal_id: str
    objective: str

    def __post_init__(self) -> None:
        if not self.goal_id.strip():
            raise ValueError("goal_id must be non-empty")
        if not self.objective.strip():
            raise ValueError("objective must be non-empty")


@dataclass(frozen=True, slots=True)
class PersistentGoalCheckpoint:
    """Versioned controller checkpoint; runtime state is persisted separately."""
    schema_version: int
    goal: PersistentGoal
    status: str
    total_cycles: int
    consecutive_errors: int
    started_at: float
    updated_at: float
    last_revision: int
    last_error: str | None = None
    progress_snapshot: ProgressMonitorSnapshot | None = None
    progress_assessment: ProgressAssessment | None = None
    strategy_snapshot: StrategySelectorSnapshot | None = None
    strategy_recommendation: StrategyRecommendation | None = None
    principal_id: str | None = None


@dataclass(frozen=True, slots=True)
class PersistentRunResult:
    """Outcome of one bounded run/resume invocation."""
    status: str
    cycles_run: int
    total_cycles: int
    last_step: CognitiveRuntimeStep | None
    checkpoint: PersistentGoalCheckpoint


CompletionCheck = Callable[[CognitiveRuntimeState, CognitiveRuntimeStep], bool | Any]
CheckpointWriter = Callable[[PersistentGoalCheckpoint, CognitiveRuntimeState], Any]


class PersistentCognitionRunner:
    """Keep an objective alive across repeated, governed cognitive cycles.

    The runner does not own or mutate cognitive state. It calls
    UnifiedCognitiveRuntime.step(), checks externally defined completion
    criteria, and optionally hands a paired controller/runtime snapshot to a
    caller-provided durable checkpoint writer.

    A checkpoint contains controller metadata only. The caller must persist
    the supplied CognitiveRuntimeState using its chosen durable store and
    restore that state into UnifiedCognitiveRuntime before resuming.

    With learn_from_evidence enabled, an independently evaluated governed
    result supplies a missing strategy reward (1 or 0). Useful evidence
    counts once unless already counted by the progress evaluator. Only
    is_complete determines completion.
    """

    STATUSES = frozenset({
        "ready", "running", "paused", "stopped", "completed",
        "budget_exhausted", "failed",
    })

    def __init__(
        self,
        runtime: UnifiedCognitiveRuntime | GovernedCognitiveRuntime,
        goal: PersistentGoal,
        *,
        is_complete: CompletionCheck,
        checkpoint_writer: CheckpointWriter | None = None,
        checkpoint: PersistentGoalCheckpoint | None = None,
        progress_evaluator: Callable[[CognitiveRuntimeState, CognitiveRuntimeStep], ProgressSignal] | None = None,
        progress_monitor: PersistentProgressMonitor | None = None,
        learn_from_evidence: bool = False,
        strategy_selector: GeometricStrategySelector | None = None,
        strategy_context_encoder: Callable[[CognitiveRuntimeState, CognitiveRuntimeStep], Any] | None = None,
        max_consecutive_errors: int = 3,
        retry_backoff_seconds: float = 1.0,
        clock: Callable[[], float] = time,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        if max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be >= 1")
        if not isfinite(retry_backoff_seconds) or retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be finite and >= 0")
        self.runtime, self.goal = runtime, goal
        self.is_complete, self.checkpoint_writer = is_complete, checkpoint_writer
        monitor_was_supplied = progress_monitor is not None
        if progress_monitor is not None and progress_evaluator is None:
            raise ValueError("progress_monitor requires a progress_evaluator")
        if learn_from_evidence and progress_evaluator is None:
            raise ValueError("learn_from_evidence requires a progress_evaluator")
        self.learn_from_evidence = learn_from_evidence
        self.progress_evaluator = progress_evaluator
        self.progress_monitor = progress_monitor or (
            PersistentProgressMonitor() if progress_evaluator is not None else None
        )
        if strategy_selector is not None and progress_evaluator is None:
            raise ValueError("strategy_selector requires a progress_evaluator")
        self.strategy_selector = strategy_selector
        self.strategy_context_encoder = (
            strategy_context_encoder or encode_runtime_context
            if strategy_selector is not None else strategy_context_encoder
        )
        self._last_progress_assessment: ProgressAssessment | None = None
        self._last_strategy_recommendation: StrategyRecommendation | None = None
        self.max_consecutive_errors = int(max_consecutive_errors)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self._clock, self._sleep = clock, sleep
        self._run_lock = asyncio.Lock()
        self._pause_requested = asyncio.Event()
        self._stop_requested = asyncio.Event()
        now = float(clock())
        principal_id = (
            runtime.monitor.registry.principal_of(runtime.session)
            if isinstance(runtime, GovernedCognitiveRuntime) else None
        )
        if checkpoint is None:
            self._checkpoint = PersistentGoalCheckpoint(
                1, goal, "ready", 0, 0, now, now, runtime.state.revision,
                principal_id=principal_id,
            )
        else:
            self._validate_checkpoint(checkpoint)
            if checkpoint.principal_id != principal_id:
                raise ValueError("checkpoint principal does not match runtime")
            if checkpoint.goal != goal:
                raise ValueError("checkpoint goal does not match requested goal")
            if checkpoint.last_revision != runtime.state.revision:
                raise ValueError("checkpoint revision does not match restored runtime state")
            if checkpoint.progress_snapshot is not None:
                if not monitor_was_supplied:
                    raise ValueError("restoring progress state requires an explicitly configured progress_monitor")
                assert self.progress_monitor is not None
                self.progress_monitor.restore(checkpoint.progress_snapshot)
            if checkpoint.strategy_snapshot is not None:
                if strategy_selector is None:
                    raise ValueError("restoring strategy state requires an explicitly configured strategy_selector")
                strategy_selector.restore(checkpoint.strategy_snapshot)
            self._last_progress_assessment = checkpoint.progress_assessment
            self._last_strategy_recommendation = checkpoint.strategy_recommendation
            self._checkpoint = checkpoint

    @staticmethod
    def _validate_checkpoint(checkpoint: PersistentGoalCheckpoint) -> None:
        if checkpoint.schema_version != 1:
            raise ValueError("unsupported persistent-goal checkpoint schema")
        if checkpoint.status not in PersistentCognitionRunner.STATUSES:
            raise ValueError("invalid persistent-goal checkpoint status")
        if checkpoint.total_cycles < 0 or checkpoint.consecutive_errors < 0:
            raise ValueError("checkpoint counters must be non-negative")
        if not all(isfinite(value) for value in (checkpoint.started_at, checkpoint.updated_at)):
            raise ValueError("checkpoint timestamps must be finite")
        if checkpoint.last_revision < 0:
            raise ValueError("checkpoint revision must be non-negative")
        if checkpoint.progress_snapshot is not None:
            if not isinstance(checkpoint.progress_snapshot, ProgressMonitorSnapshot):
                raise ValueError("checkpoint progress_snapshot has an invalid type")
            if checkpoint.progress_snapshot.signals:
                last_cycle = checkpoint.progress_snapshot.signals[-1].cycle
                if last_cycle > checkpoint.total_cycles:
                    raise ValueError("progress snapshot is ahead of the persistent goal")
        if checkpoint.progress_assessment is not None:
            if not isinstance(checkpoint.progress_assessment, ProgressAssessment):
                raise ValueError("checkpoint progress_assessment has an invalid type")
            if checkpoint.progress_assessment.cycle > checkpoint.total_cycles:
                raise ValueError("progress assessment is ahead of the persistent goal")
        if checkpoint.strategy_snapshot is not None and not isinstance(
            checkpoint.strategy_snapshot, StrategySelectorSnapshot
        ):
            raise ValueError("checkpoint strategy_snapshot has an invalid type")
        if checkpoint.strategy_recommendation is not None and not isinstance(
            checkpoint.strategy_recommendation, StrategyRecommendation
        ):
            raise ValueError("checkpoint strategy_recommendation has an invalid type")

    @property
    def checkpoint(self) -> PersistentGoalCheckpoint:
        return self._checkpoint

    def synchronize_checkpoint_revision(
        self, state: CognitiveRuntimeState,
    ) -> PersistentGoalCheckpoint:
        """Rebase an idle controller checkpoint onto externally advanced runtime state.

        This is for application facades that admit evidence between persistent-goal
        runs. It updates only the paired revision and timestamp; controller progress,
        goal identity and status remain unchanged.
        """
        if not isinstance(state, CognitiveRuntimeState):
            raise TypeError("state must be CognitiveRuntimeState")
        if self._run_lock.locked() or self._checkpoint.status == "running":
            raise RuntimeError("cannot synchronize a running persistent goal checkpoint")
        if state.revision < self._checkpoint.last_revision:
            raise ValueError("runtime revision cannot move behind the goal checkpoint")
        self._checkpoint = replace(
            self._checkpoint,
            last_revision=state.revision,
            updated_at=float(self._clock()),
        )
        return self._checkpoint

    def request_pause(self) -> None:
        """Pause after the current cognitive cycle and checkpoint the result."""
        self._pause_requested.set()

    def request_stop(self) -> None:
        """Stop after the current cycle; this is not a successful completion."""
        self._stop_requested.set()

    async def _maybe_await(self, value: Any) -> Any:
        return await value if inspect.isawaitable(value) else value

    async def _save(self, status: str, *, last_error: str | None = None) -> None:
        try:
            await self._write_checkpoint(status, last_error)
        except (Exception, asyncio.CancelledError) as exc:
            self._checkpoint = replace(
                self._checkpoint, status="failed", last_error=f"{type(exc).__name__}: {exc}",
                consecutive_errors=self._checkpoint.consecutive_errors + 1,
            )
            raise

    async def _write_checkpoint(self, status: str, last_error: str | None) -> None:
        state = self.runtime.state
        progress_snapshot = (
            self.progress_monitor.snapshot()
            if self.progress_monitor is not None
            else self._checkpoint.progress_snapshot
        )
        self._checkpoint = PersistentGoalCheckpoint(
            1, self.goal, status, self._checkpoint.total_cycles,
            self._checkpoint.consecutive_errors, self._checkpoint.started_at,
            float(self._clock()), state.revision, last_error,
            progress_snapshot, self._last_progress_assessment,
            self.strategy_selector.snapshot() if self.strategy_selector is not None else self._checkpoint.strategy_snapshot,
            self._last_strategy_recommendation,
            self._checkpoint.principal_id,
        )
        if self.checkpoint_writer is not None:
            await self._maybe_await(self.checkpoint_writer(self._checkpoint, state))

    async def _record_error(self, exc: Exception, *, retryable: bool) -> bool:
        errors = self._checkpoint.consecutive_errors + 1
        self._checkpoint = replace(self._checkpoint, consecutive_errors=errors)
        retry = retryable and errors < self.max_consecutive_errors
        await self._save("running" if retry else "failed", last_error=f"{type(exc).__name__}: {exc}")
        return retry

    async def run(
        self, *, max_cycles: int = 100, max_duration_seconds: float = 3600.0,
    ) -> PersistentRunResult:
        """Run until completion, pause/stop, failure, or an explicit resource budget."""
        if not isinstance(max_cycles, int) or max_cycles < 1:
            raise ValueError("max_cycles must be a positive integer")
        if not isfinite(max_duration_seconds) or max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be finite and positive")
        if self._checkpoint.status in {"completed", "stopped", "failed"}:
            raise RuntimeError(f"cannot resume a {self._checkpoint.status} goal")
        if self._run_lock.locked():
            raise RuntimeError("persistent goal is already running")

        async with self._run_lock:
            started = float(self._clock())
            cycles_run = 0
            retry_pending = False
            last_step: CognitiveRuntimeStep | None = None
            await self._save("running", last_error=self._checkpoint.last_error)

            while True:
                if self._stop_requested.is_set():
                    await self._save("stopped")
                    break
                if self._pause_requested.is_set():
                    await self._save("paused", last_error=self._checkpoint.last_error)
                    self._pause_requested.clear()
                    break
                remaining = max_duration_seconds - max(0.0, float(self._clock()) - started)
                if cycles_run >= max_cycles or remaining <= 0:
                    await self._save("budget_exhausted", last_error=self._checkpoint.last_error)
                    break
                if retry_pending:
                    retry_pending = False
                    await self._maybe_await(self._sleep(min(self.retry_backoff_seconds, remaining)))
                    continue

                try:
                    decision_context = (
                        encode_runtime_context(self.runtime.state)
                        if self.strategy_selector is not None and self.strategy_context_encoder is encode_runtime_context else None
                    )
                    last_step = await self.runtime.step(
                        self.goal.objective,
                        context_metadata={
                            "persistent": True,
                            "persistent_goal_id": self.goal.goal_id,
                            "persistent_cycle": self._checkpoint.total_cycles + 1,
                            "previous_error": self._checkpoint.last_error,
                            "progress_assessment": (
                                None if self._last_progress_assessment is None else {
                                    "stalled": self._last_progress_assessment.stalled,
                                    "repeated_strategy": self._last_progress_assessment.repeated_strategy,
                                    "suggested_strategy": self._last_progress_assessment.suggested_strategy,
                                    "reason": self._last_progress_assessment.reason,
                                }
                            ),
                            "strategy_recommendation": (
                                None if self._last_strategy_recommendation is None else {
                                    "strategy": self._last_strategy_recommendation.strategy,
                                    "confidence": self._last_strategy_recommendation.confidence,
                                    "score": self._last_strategy_recommendation.score,
                                    "evidence_weight": self._last_strategy_recommendation.evidence_weight,
                                }
                            ),
                        },
                    )
                except Exception as exc:
                    unchanged = self.runtime.state.revision == self._checkpoint.last_revision
                    if not await self._record_error(exc, retryable=unchanged):
                        break
                    retry_pending = self.retry_backoff_seconds > 0
                    continue

                cycles_run += 1
                completed_state = self.runtime.state
                self._checkpoint = replace(
                    self._checkpoint, total_cycles=self._checkpoint.total_cycles + 1,
                    last_revision=completed_state.revision, updated_at=float(self._clock()), last_error=None,
                )
                complete = False
                try:
                    complete = bool(await self._maybe_await(
                        self.is_complete(completed_state, last_step)
                    ))
                    if self.progress_evaluator is not None:
                        signal = await self._maybe_await(
                            self.progress_evaluator(self.runtime.state, last_step)
                        )
                        if not isinstance(signal, ProgressSignal):
                            raise TypeError("progress_evaluator must return ProgressSignal")
                        if signal.cycle != self._checkpoint.total_cycles:
                            raise ValueError("progress signal cycle must match persistent goal cycle")
                        if (
                            self.learn_from_evidence
                            and isinstance(self.runtime, GovernedCognitiveRuntime)
                            and last_step.action_executed
                            and isinstance(last_step.evidence_useful, bool)
                        ):
                            useful = last_step.evidence_useful
                            signal = replace(
                                signal,
                                evidence_added=max(signal.evidence_added, int(useful)),
                                strategy_reward=(
                                    float(useful) if signal.strategy_reward is None else signal.strategy_reward
                                ),
                            )
                        assert self.progress_monitor is not None
                        self._last_progress_assessment = self.progress_monitor.record(signal)
                    if self.strategy_selector is not None:
                        assert self.strategy_context_encoder is not None
                        context = await self._maybe_await(
                            self.strategy_context_encoder(self.runtime.state, last_step)
                        )
                        if signal.strategy_reward is not None:
                            self.strategy_selector.record_outcome(
                                decision_context if decision_context is not None else context, signal.strategy,
                                reward=signal.strategy_reward,
                                cost=signal.strategy_cost,
                            )
                        self._last_strategy_recommendation = (
                            self.strategy_selector.recommend(context)
                        )
                except Exception as exc:
                    retryable = not complete and not last_step.action_executed
                    if not await self._record_error(exc, retryable=retryable):
                        break
                    retry_pending = self.retry_backoff_seconds > 0
                    continue

                # A successful completion check resets the consecutive-error
                # streak. Persistence failures intentionally propagate: repeating
                # a cognitive step after an unsuccessful checkpoint is unsafe.
                self._checkpoint = replace(self._checkpoint, consecutive_errors=0)
                if complete:
                    await self._save("completed")
                    break
                if cycles_run < max_cycles:
                    await self._save("running")

            return PersistentRunResult(
                self._checkpoint.status, cycles_run, self._checkpoint.total_cycles,
                last_step, self._checkpoint,
            )


__all__ = [
    "PersistentCognitionRunner", "PersistentGoal",
    "PersistentGoalCheckpoint", "PersistentRunResult",
]
