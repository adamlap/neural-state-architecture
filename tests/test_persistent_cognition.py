from __future__ import annotations

import pytest

from nsa.cognition.model import CognitiveProposal
from nsa.runtime.persistent_cognition import (
    PersistentCognitionRunner, PersistentGoal, PersistentGoalCheckpoint,
)
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class SequenceModel:
    def __init__(self, *, fail_first=0):
        self.calls = 0
        self.fail_first = fail_first
        self.metadata_history = []

    async def propose(self, context):
        self.calls += 1
        self.metadata_history.append(dict(context.metadata))
        if self.calls <= self.fail_first:
            raise RuntimeError("temporary model failure")
        return CognitiveProposal(confidence=0.5)


@pytest.mark.asyncio
async def test_runner_repeats_until_goal_is_verified_complete():
    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    saved = []
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g-1", "investigate the problem"),
        is_complete=lambda state, step: state.cycle_count >= 3,
        checkpoint_writer=lambda checkpoint, state: saved.append((checkpoint, state.revision)),
    )
    result = await runner.run(max_cycles=10)
    assert result.status == "completed"
    assert result.cycles_run == result.total_cycles == 3
    assert model.calls == 3
    assert saved[-1][0].status == "completed"
    assert saved[-1][1] == result.checkpoint.last_revision


@pytest.mark.asyncio
async def test_runner_respects_cycle_budget_and_resumes_from_checkpoint():
    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    goal = PersistentGoal("g-2", "work until complete")
    runner = PersistentCognitionRunner(runtime, goal, is_complete=lambda state, step: state.cycle_count >= 4)
    first = await runner.run(max_cycles=2)
    assert first.status == "budget_exhausted" and first.total_cycles == 2
    resumed = PersistentCognitionRunner(
        runtime, goal, is_complete=lambda state, step: state.cycle_count >= 4,
        checkpoint=first.checkpoint,
    )
    second = await resumed.run(max_cycles=5)
    assert second.status == "completed" and second.total_cycles == 4


@pytest.mark.asyncio
async def test_runner_retries_transient_model_errors_and_records_them():
    model = SequenceModel(fail_first=1)
    runtime = UnifiedCognitiveRuntime(model)
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g-3", "recover and continue"),
        is_complete=lambda state, step: state.cycle_count >= 1,
        max_consecutive_errors=2, retry_backoff_seconds=0,
    )
    result = await runner.run(max_cycles=3)
    assert result.status == "completed"
    assert result.total_cycles == 1 and model.calls == 2


@pytest.mark.asyncio
async def test_runner_fails_closed_after_consecutive_errors():
    model = SequenceModel(fail_first=5)
    runtime = UnifiedCognitiveRuntime(model)
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g-4", "retry safely"),
        is_complete=lambda state, step: False,
        max_consecutive_errors=2, retry_backoff_seconds=0,
    )
    result = await runner.run(max_cycles=5)
    assert result.status == "failed"
    assert result.checkpoint.consecutive_errors == 2
    assert "temporary model failure" in result.checkpoint.last_error


@pytest.mark.asyncio
async def test_runner_can_be_paused_and_checkpointed_between_cycles():
    runtime = UnifiedCognitiveRuntime(SequenceModel())
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g-5", "pause cleanly"),
        is_complete=lambda state, step: False,
    )
    async def pause_after_first(checkpoint, state):
        if checkpoint.total_cycles == 1:
            runner.request_pause()
    runner.checkpoint_writer = pause_after_first
    result = await runner.run(max_cycles=10)
    assert result.status == "paused" and result.total_cycles == 1
    assert result.checkpoint.last_revision == runtime.state.revision


def test_checkpoint_validation_rejects_unknown_schema_and_mismatched_goal():
    goal = PersistentGoal("g-6", "validate restore")
    checkpoint = PersistentGoalCheckpoint(
        99, goal, "paused", 1, 0, 1.0, 2.0, 1,
    )
    with pytest.raises(ValueError, match="schema"):
        PersistentCognitionRunner(
            UnifiedCognitiveRuntime(SequenceModel()), goal,
            is_complete=lambda state, step: False, checkpoint=checkpoint,
        )


@pytest.mark.asyncio
async def test_checkpoint_writer_failure_propagates_without_repeating_cognition():
    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    async def broken_writer(checkpoint, state):
        if checkpoint.total_cycles:
            raise OSError("checkpoint store unavailable")
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g-7", "do not duplicate a committed cycle"),
        is_complete=lambda state, step: False,
        checkpoint_writer=broken_writer,
    )
    with pytest.raises(OSError, match="checkpoint store unavailable"):
        await runner.run(max_cycles=3)
    assert model.calls == 1
    assert runtime.state.cycle_count == 1


def test_checkpoint_requires_matching_runtime_revision():
    goal = PersistentGoal("g-8", "restore matching state")
    checkpoint = PersistentGoalCheckpoint(
        1, goal, "paused", 1, 0, 1.0, 2.0, 99,
    )
    with pytest.raises(ValueError, match="revision"):
        PersistentCognitionRunner(
            UnifiedCognitiveRuntime(SequenceModel()), goal,
            is_complete=lambda state, step: False, checkpoint=checkpoint,
        )


@pytest.mark.asyncio
async def test_progress_monitor_influences_next_cycle_and_survives_resume():
    from nsa.runtime.persistent_progress import (
        PersistentProgressMonitor, ProgressSignal,
    )

    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    goal = PersistentGoal("g-progress", "make measurable progress")
    monitor = PersistentProgressMonitor(
        patience=2, strategies=("search", "experiment"),
    )
    evaluator = lambda state, step: ProgressSignal(
        cycle=state.cycle_count,
        evidence_added=0,
        strategy="search",
    )
    first_runner = PersistentCognitionRunner(
        runtime, goal,
        is_complete=lambda state, step: state.cycle_count >= 3,
        progress_evaluator=evaluator,
        progress_monitor=monitor,
    )
    first = await first_runner.run(max_cycles=2)
    assert first.status == "budget_exhausted"
    assert first.checkpoint.progress_snapshot is not None
    assert len(first.checkpoint.progress_snapshot.signals) == 2
    assert first.checkpoint.progress_assessment is not None
    assert first.checkpoint.progress_assessment.stalled
    assert first.checkpoint.progress_assessment.suggested_strategy == "experiment"

    restored_monitor = PersistentProgressMonitor(
        patience=2, strategies=("search", "experiment"),
    )
    resumed_runner = PersistentCognitionRunner(
        runtime, goal,
        is_complete=lambda state, step: state.cycle_count >= 3,
        progress_evaluator=evaluator,
        progress_monitor=restored_monitor,
        checkpoint=first.checkpoint,
    )
    result = await resumed_runner.run(max_cycles=2)
    assert result.status == "completed"
    assert len(result.checkpoint.progress_snapshot.signals) == 3
    assert result.checkpoint.progress_assessment.suggested_strategy == "experiment"


def test_checkpoint_with_progress_snapshot_requires_matching_monitor():
    from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal

    goal = PersistentGoal("g-progress-restore", "restore progress state")
    monitor = PersistentProgressMonitor(patience=2)
    monitor.record(ProgressSignal(cycle=1))
    checkpoint = PersistentGoalCheckpoint(
        1, goal, "paused", 1, 0, 1.0, 2.0, 0,
        None, monitor.snapshot(),
    )
    with pytest.raises(ValueError, match="progress_monitor"):
        PersistentCognitionRunner(
            UnifiedCognitiveRuntime(SequenceModel()), goal,
            is_complete=lambda state, step: False,
            checkpoint=checkpoint,
        )


@pytest.mark.asyncio
async def test_geometric_strategy_learning_is_checkpointed_and_resumed():
    from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal
    from nsa.runtime.persistent_strategy import GeometricStrategySelector

    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    goal = PersistentGoal("g-strategy", "learn which strategy works")
    selector = GeometricStrategySelector(
        ("search", "experiment"), exploration=0.0, cost_weight=0.0,
    )
    evaluator = lambda state, step: ProgressSignal(
        cycle=state.cycle_count,
        strategy="search",
        strategy_reward=0.9,
        strategy_cost=0.1,
    )
    encoder = lambda state, step: (0.25, 0.75)
    first_runner = PersistentCognitionRunner(
        runtime, goal,
        is_complete=lambda state, step: state.cycle_count >= 3,
        progress_evaluator=evaluator,
        progress_monitor=PersistentProgressMonitor(),
        strategy_selector=selector,
        strategy_context_encoder=encoder,
    )
    first = await first_runner.run(max_cycles=2)
    assert first.status == "budget_exhausted"
    assert first.checkpoint.strategy_snapshot is not None
    assert len(first.checkpoint.strategy_snapshot.experiences) == 2
    assert first.checkpoint.strategy_recommendation is not None
    assert first.checkpoint.strategy_recommendation.strategy == "search"
    assert model.metadata_history[1]["runtime_context"]["strategy_recommendation"]["strategy"] == "search"

    restored_selector = GeometricStrategySelector(
        ("search", "experiment"), exploration=0.0, cost_weight=0.0,
    )
    resumed = PersistentCognitionRunner(
        runtime, goal,
        is_complete=lambda state, step: state.cycle_count >= 3,
        progress_evaluator=evaluator,
        progress_monitor=PersistentProgressMonitor(),
        strategy_selector=restored_selector,
        strategy_context_encoder=encoder,
        checkpoint=first.checkpoint,
    )
    result = await resumed.run(max_cycles=2)
    assert result.status == "completed"
    assert len(result.checkpoint.strategy_snapshot.experiences) == 3
    assert result.checkpoint.strategy_recommendation.strategy == "search"


def test_strategy_checkpoint_requires_explicit_selector_on_restore():
    from nsa.runtime.persistent_strategy import GeometricStrategySelector

    goal = PersistentGoal("g-strategy-restore", "restore learned strategy")
    selector = GeometricStrategySelector(("search", "experiment"))
    selector.record_outcome((0.1,), "search", reward=0.9)
    checkpoint = PersistentGoalCheckpoint(
        1, goal, "paused", 1, 0, 1.0, 2.0, 0,
        strategy_snapshot=selector.snapshot(),
    )
    with pytest.raises(ValueError, match="strategy_selector"):
        PersistentCognitionRunner(
            UnifiedCognitiveRuntime(SequenceModel()), goal,
            is_complete=lambda state, step: False,
            checkpoint=checkpoint,
        )
