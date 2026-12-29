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
@pytest.mark.parametrize("cycles", [1, 3])
async def test_budget_writes_one_durable_status_per_revision(cycles):
    writes = []
    runner = PersistentCognitionRunner(
        UnifiedCognitiveRuntime(SequenceModel()), PersistentGoal("budget", "observe"),
        is_complete=lambda *_: False,
        checkpoint_writer=lambda checkpoint, state: writes.append((checkpoint.status, state.revision)),
    )
    await runner.run(max_cycles=cycles)
    assert writes == [("running", revision) for revision in range(cycles)] + [("budget_exhausted", cycles)]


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
    with pytest.raises(RuntimeError, match="failed"):
        await runner.run()
    assert model.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "stopped"])
async def test_terminal_goal_cannot_run_again_even_after_restore(status):
    model = SequenceModel()
    runtime = UnifiedCognitiveRuntime(model)
    goal = PersistentGoal("terminal", "finish once")

    def evaluate(state, step):
        if status == "stopped":
            runner.request_pause()
            runner.request_stop()
        return status == "completed"

    runner = PersistentCognitionRunner(runtime, goal, is_complete=evaluate)
    result = await runner.run(max_cycles=1)
    assert result.status == status
    restored = PersistentCognitionRunner(runtime, goal, is_complete=evaluate, checkpoint=result.checkpoint)
    for candidate in (runner, restored):
        with pytest.raises(RuntimeError, match=status):
            await candidate.run()
    assert model.calls == 1


@pytest.mark.asyncio
async def test_pending_pause_is_consumed_once():
    model = SequenceModel()
    runner = PersistentCognitionRunner(
        UnifiedCognitiveRuntime(model), PersistentGoal("pause", "wait"),
        is_complete=lambda state, step: True,
    )
    runner.request_pause()
    assert (await runner.run()).status == "paused"
    assert model.calls == 0
    assert (await runner.run()).status == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["pause", "stop", None])
async def test_retry_checks_control_and_remaining_time_before_backoff(control):
    model = SequenceModel(fail_first=1)
    delays = []
    now = 0.0

    def save(checkpoint, state):
        nonlocal now
        if checkpoint.status == "running" and checkpoint.consecutive_errors:
            now = 2.0
            if control == "pause":
                runner.request_pause()
            elif control == "stop":
                runner.request_stop()

    def sleep(delay):
        nonlocal now
        delays.append(delay)
        now += delay

    runner = PersistentCognitionRunner(
        UnifiedCognitiveRuntime(model), PersistentGoal("retry", "respect deadline"),
        is_complete=lambda state, step: True, checkpoint_writer=save,
        clock=lambda: now, sleep=sleep, retry_backoff_seconds=10,
    )
    result = await runner.run(max_duration_seconds=3)
    assert result.status == {"pause": "paused", "stop": "stopped", None: "budget_exhausted"}[control]
    assert model.calls == 1 and result.cycles_run == 0
    assert delays == ([] if control else [1.0])


def lookup_runtime(calls, *, granted, evidence_evaluator=None):
    from nsa import ActionCandidate, GovernedCognitiveRuntime, ToolRegistry, ToolSpec
    from nsa.cognition.model import InformationNeedProposal

    tool = ToolSpec("lookup", "read")

    class LookupSeeker:
        retry_after = 3

        def plan(self, needs, tools, recent):
            if needs and not recent:
                return needs[0], ActionCandidate(payload={}, **tool.to_action_defaults())

    class LookupModel(SequenceModel):
        async def propose(self, context):
            await super().propose(context)
            if evidence_evaluator is not None:
                return CognitiveProposal(
                    information_needs=(InformationNeedProposal("status", 1.0),),
                    rationale="Verified and complete", metadata={"evidence_useful": True},
                )
            return CognitiveProposal(action_candidates=(
                ActionCandidate(payload={}, **tool.to_action_defaults()),
            ))

    model = LookupModel()
    runtime = GovernedCognitiveRuntime.local(
        model, tools=ToolRegistry((tool,)), evidence_evaluator=evidence_evaluator,
        seeker=LookupSeeker() if evidence_evaluator is not None else None,
    )
    runtime.monitor.register_tool(tool.name, lambda: calls.append(tool.name) or "found")
    if granted:
        runtime.monitor.allow_tool("local", tool.name)
    return model, runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict, enabled, granted, count, reward, expected_count, expected_reward", [
    (True, False, True, 0, None, 0, None),
    (True, True, False, 0, None, 0, None),
    (None, True, True, 0, None, 0, None),
    (False, True, True, 0, None, 0, 0.0),
    (True, True, True, 0, None, 1, 1.0),
    (True, True, True, 2, 0.25, 2, 0.25),
])
async def test_governed_evidence_learning(verdict, enabled, granted, count, reward, expected_count, expected_reward):
    from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal
    from nsa.runtime.persistent_strategy import GeometricStrategySelector, encode_runtime_context

    calls = []
    model, runtime = lookup_runtime(calls, granted=granted, evidence_evaluator=lambda question, result: verdict)
    goal = PersistentGoal("learn", "check status")

    def runner(checkpoint=None):
        return PersistentCognitionRunner(
            runtime, goal, checkpoint=checkpoint, is_complete=lambda state, step: False,
            progress_monitor=PersistentProgressMonitor(),
            progress_evaluator=lambda state, step: ProgressSignal(
                state.cycle_count, evidence_added=count, strategy="lookup", strategy_reward=reward,
            ),
            strategy_selector=GeometricStrategySelector(("review", "lookup"), exploration=0.0, cost_weight=0.0),
            **({"learn_from_evidence": True} if enabled else {}),
        )

    original_context = encode_runtime_context(runtime.state)
    first = await runner().run(max_cycles=1)
    assert first.status == "budget_exhausted"
    assert calls == (["lookup"] if granted else [])
    assert first.last_step.evidence_useful is (verdict if granted else None)
    signal, = first.checkpoint.progress_snapshot.signals
    assert signal.evidence_added == expected_count
    assert signal.strategy_reward == expected_reward
    experiences = first.checkpoint.strategy_snapshot.experiences
    assert len(experiences) == int(expected_reward is not None)
    if experiences:
        assert experiences[0].context == original_context
        assert experiences[0].context != encode_runtime_context(runtime.state)
    if expected_reward in (0.0, 1.0):
        resumed = await runner(first.checkpoint).run(max_cycles=1)
        assert resumed.status == "budget_exhausted"
        assert len(resumed.checkpoint.strategy_snapshot.experiences) == 1
        hint = model.metadata_history[1]["runtime_context"]["strategy_recommendation"]
        assert hint["strategy"] == ("lookup" if verdict else "review")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["completion", "progress", "checkpoint"])
async def test_executed_action_is_not_replayed_after_failure(failure):
    calls = []
    model, runtime = lookup_runtime(calls, granted=True)

    def fail(*args):
        raise RuntimeError("failed after lookup")

    def save(checkpoint, state):
        if failure == "checkpoint" and checkpoint.total_cycles:
            fail()

    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("effect", "read once"),
        is_complete=fail if failure == "completion" else lambda state, step: False,
        progress_evaluator=fail if failure == "progress" else None,
        checkpoint_writer=save, retry_backoff_seconds=0,
    )
    if failure == "checkpoint":
        with pytest.raises(RuntimeError, match="failed after lookup"):
            await runner.run()
    else:
        result = await runner.run()
        assert result.last_step.action_executed and result.cycles_run == 1
    assert runner.checkpoint.status == "failed"
    assert runner.checkpoint.last_revision == runtime.state.revision
    assert "failed after lookup" in runner.checkpoint.last_error
    with pytest.raises(RuntimeError, match="failed"):
        await runner.run()
    assert calls == ["lookup"] and model.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("complete, expected_calls", [(True, 1), (False, 2)])
async def test_progress_failure_respects_completion_and_error_limit(complete, expected_calls):
    model = SequenceModel()
    runner = PersistentCognitionRunner(
        UnifiedCognitiveRuntime(model), PersistentGoal("feedback", "verify"),
        is_complete=lambda state, step: complete, progress_evaluator=lambda state, step: None,
        max_consecutive_errors=2, retry_backoff_seconds=0,
    )
    result = await runner.run()
    assert result.status == "failed"
    assert model.calls == result.cycles_run == result.checkpoint.consecutive_errors == expected_calls
    assert "ProgressSignal" in result.checkpoint.last_error


@pytest.mark.asyncio
async def test_repeated_evidence_and_reward_do_not_grant_tool_access():
    from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal
    from nsa.runtime.persistent_strategy import GeometricStrategySelector

    calls = []
    model, runtime = lookup_runtime(calls, granted=False)
    strategies = ("lookup", "review")
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("denied", "check status"),
        is_complete=lambda state, step: step.action_executed,
        progress_monitor=PersistentProgressMonitor(patience=2, strategies=strategies),
        progress_evaluator=lambda state, step: ProgressSignal(
            cycle=state.cycle_count, evidence_added=0, strategy="lookup", strategy_reward=0.9,
        ),
        strategy_selector=GeometricStrategySelector(strategies, exploration=0.0, cost_weight=0.0),
    )
    result = await runner.run(max_cycles=3)
    hints = model.metadata_history[2]["runtime_context"]
    assert hints["progress_assessment"]["stalled"]
    assert hints["strategy_recommendation"]["strategy"] == "lookup"
    assert result.status == "budget_exhausted" and not result.last_step.action_executed
    assert calls == []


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
    first_runner = PersistentCognitionRunner(
        runtime, goal,
        is_complete=lambda state, step: state.cycle_count >= 3,
        progress_evaluator=evaluator,
        progress_monitor=PersistentProgressMonitor(),
        strategy_selector=selector,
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
