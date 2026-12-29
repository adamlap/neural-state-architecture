import asyncio
from dataclasses import replace

import pytest

from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.governance import AccessDenied
from nsa.runtime.anticipation import AnticipatoryController
from nsa.runtime.goal_store import GoalStore
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal
from nsa.runtime.persistent_strategy import GeometricStrategySelector
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation


class Model:
    def __init__(self):
        self.calls = 0

    async def propose(self, context):
        self.calls += 1
        return CognitiveProposal(
            belief_updates=({"claim": context.state.memory[0].content},),
            predictions=(Prediction("rain", metadata={"prediction_id": str(context.state.revision)}),),
        )


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "goal.json"
    runtime = GovernedCognitiveRuntime.local(Model(), principal="alice", max_predictions=1)
    asyncio.run(runtime.add_memory(MemoryRecord(
        "note", MemoryKind.SEMANTIC, "cloudy", "test", 0.9, MemoryValidation.PROVISIONAL, 1.0,
    )))
    asyncio.run(runtime.add_observation({"pressure": 1000}))
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("weather", "forecast"), is_complete=lambda *_: False,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    result = asyncio.run(runner.run(max_cycles=2))
    assert result.status == "budget_exhausted"
    return path, runtime, result.checkpoint


@pytest.mark.asyncio
async def test_restart_probe_requires_fresh_instance_and_checks_future_behavior(tmp_path):
    from research.consciousness_harness import restart_probe

    class Fixed:
        def propose(self, context):
            return CognitiveProposal(rationale=str(context.state.cycle_count))

    path = tmp_path / "probe.json"
    runtime = GovernedCognitiveRuntime.local(Fixed(), clock=lambda: 1.0)
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("test", "continue"), is_complete=lambda *_: False,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    await runner.run(max_cycles=1)

    def restore():
        return GovernedCognitiveRuntime.restore_local(path, Fixed(), clock=lambda: 1.0)[0]

    with pytest.raises(ValueError, match="fresh"):
        await restart_probe(runtime, lambda: runtime, ["next"])
    report = await restart_probe(runtime, restore, ["next", "again"])
    assert report["equivalent"], report


@pytest.mark.asyncio
async def test_pending_appraisal_survives_restart_once(saved):
    path, _, checkpoint = saved

    def judge(items):
        return [{"pressure": item["pressure"] / 1000} for item in items]

    def restore():
        return GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice", appraiser=judge)[0]

    runtime = restore()
    await runtime.add_observation({"pressure": 950})
    runtime.checkpoint_writer(path)(replace(checkpoint, last_revision=runtime.state.revision), runtime.state)
    resumed = restore()
    for instance in (runtime, resumed):
        await instance.step("forecast")
        await instance.step("forecast")
        assert instance.state.trends[0].count == 1 and not instance.state.pending_appraisals
    assert resumed.state.trends == runtime.state.trends


@pytest.mark.asyncio
async def test_pending_retrieval_survives_restart_and_failed_proposal(saved):
    path, runtime, checkpoint = saved
    seen = []

    class Retry:
        async def propose(self, context):
            seen.append(tuple(item.content for item in context.state.memory))
            if len(seen) == 1:
                raise RuntimeError("offline")
            return CognitiveProposal()

    newer = tuple(f"station{index}" for index in range(5))
    for name in newer:
        await runtime.add_memory(MemoryRecord(
            name, MemoryKind.SEMANTIC, name, "test", 0.9, MemoryValidation.PROVISIONAL, 1.0,
        ))
    await runtime.add_observation({"text": "cloudy"})
    state = runtime.state
    runtime.checkpoint_writer(path)(replace(checkpoint, last_revision=state.revision), state)
    resumed = GovernedCognitiveRuntime.restore_local(path, Retry(), principal="alice")[0]
    with pytest.raises(RuntimeError, match="offline"):
        await resumed.step("forecast")
    await resumed.step("forecast")
    await resumed.step("forecast")
    assert seen == [("cloudy",), ("cloudy",), newer]


def test_restore_rejects_invalid_pending_retrieval(saved):
    path, _, _ = saved
    store = GoalStore(path)
    checkpoint, state, governance = store.load()
    invalid = replace(state, pending_retrieval=((state.revision, len(state.observations)),))
    store.save(checkpoint, invalid, governance=governance)
    with pytest.raises(ValueError, match="invalid pending retrieval position"):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice")


@pytest.mark.asyncio
async def test_controlled_restart_preserves_only_active_memory(tmp_path):
    path = tmp_path / "controlled.json"
    runtime = GovernedCognitiveRuntime.local(Model(), working_memory_controls=True, max_memory=2)
    note = MemoryRecord("old", MemoryKind.SEMANTIC, "cloudy", "test", 0.9, MemoryValidation.PROVISIONAL, 1.0)
    await runtime.add_memory(replace(note, record_id="evicted"))
    source = await runtime.add_memory(note)
    active = replace(note, record_id="active")
    await runtime.add_memory(active)
    assert await runtime.consolidate_memory() == ("old",)
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("weather", "forecast"), is_complete=lambda *_: False,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    await runner.run(max_cycles=1)
    restored, checkpoint = GovernedCognitiveRuntime.restore_local(path, Model())
    assert restored.state.memory == (active,)
    assert restored.monitor.read(restored.session, source) == note
    with pytest.raises(ValueError, match="already admitted"):
        await restored.add_memory(note)
    assert await restored.forget_memory(["active"]) == ("active",)
    checkpoint = replace(checkpoint, last_revision=restored.state.revision)
    restored.checkpoint_writer(path)(checkpoint, restored.state)
    reopened, _ = GovernedCognitiveRuntime.restore_local(path, Model())
    assert reopened.state.memory == ()
    store = GoalStore(path)
    checkpoint, state, data = store.load()
    store.save(checkpoint, replace(state, memory=(active,)), governance=data)
    with pytest.raises(ValueError, match="memory records"):
        GovernedCognitiveRuntime.restore_local(path, Model())


def test_restore_and_continue(saved):
    path, original, checkpoint = saved
    model = Model()
    runtime, restored = GovernedCognitiveRuntime.restore_local(path, model, principal="alice")
    assert model.calls == 0
    assert restored == checkpoint
    assert runtime.session != original.session
    assert runtime.state == original.state
    assert runtime.record_ids == original.record_ids
    assert runtime._context == original._context
    runner = PersistentCognitionRunner(
        runtime, restored.goal, checkpoint=restored, is_complete=lambda *_: True,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    result = asyncio.run(runner.run(max_cycles=1))
    assert result.status == "completed"
    assert result.total_cycles == 3
    assert model.calls == 1
    reopened, final = GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice")
    assert final == result.checkpoint
    assert reopened.state == runtime.state


@pytest.mark.asyncio
async def test_resume_local_goal_with_anticipation_and_learned_strategy(tmp_path):
    class ReplacementModel:
        def __init__(self):
            self.contexts = []

        async def propose(self, context):
            self.contexts.append(context)
            return CognitiveProposal(action_candidates=(ActionCandidate(
                "lookup", payload={"question": "weather"}, required_capabilities=("read",),
            ),))

    path = tmp_path / "forecast.json"
    goal = PersistentGoal("weather", "forecast rainfall")
    tool = ToolSpec("lookup", "read")

    def runner(runtime, checkpoint=None):
        return PersistentCognitionRunner(
            runtime, goal, checkpoint=checkpoint, checkpoint_writer=runtime.checkpoint_writer(path),
            is_complete=lambda state, step: state.cycle_count == 3,
            progress_monitor=PersistentProgressMonitor(),
            progress_evaluator=lambda state, step: ProgressSignal(
                cycle=state.cycle_count, strategy="inspect", strategy_reward=0.9,
            ),
            strategy_selector=GeometricStrategySelector(
                ("lookup", "inspect"), exploration=0.0, cost_weight=0.0,
            ),
        )

    original = GovernedCognitiveRuntime.local(
        Model(), principal="alice", anticipator=AnticipatoryController(), tools=ToolRegistry((tool,)),
    )
    calls = []
    original.monitor.register_tool("lookup", lambda question: calls.append(question))
    original.monitor.allow_tool("alice", "lookup")
    assert original.monitor.authorize(original.session, "lookup", {"question": "weather"})
    await original.add_memory(MemoryRecord(
        "note", MemoryKind.SEMANTIC, "cloudy", "test", 0.9, MemoryValidation.PROVISIONAL, 1.0,
    ))
    first = await runner(original).run(max_cycles=2)
    assert first.status == "budget_exhausted"
    saved_checkpoint = first.checkpoint
    assert len(saved_checkpoint.progress_snapshot.signals) == 2
    assert len(saved_checkpoint.strategy_snapshot.experiences) == 2
    assert saved_checkpoint.strategy_recommendation.strategy == "inspect"

    model = ReplacementModel()
    restored, checkpoint = GovernedCognitiveRuntime.restore_local(
        path, model, principal="alice", anticipator=AnticipatoryController(), tools=ToolRegistry((tool,)),
    )
    assert not model.contexts
    assert restored.monitor is not original.monitor
    assert restored.session != original.session
    assert restored.state == original.state
    assert checkpoint == saved_checkpoint
    assert checkpoint.goal == goal
    restored.monitor.register_tool("lookup", lambda question: calls.append(question))
    assert not restored.monitor.authorize(restored.session, "lookup", {"question": "weather"})
    result = await runner(restored, checkpoint).run(max_cycles=1)
    assert result.status == "completed"
    assert result.total_cycles == 3
    context, = model.contexts
    assert context.task == goal.objective
    assert context.state.memory == original.state.memory
    assert "anticipation" in context.metadata
    control = context.metadata["runtime_context"]
    assert control["persistent_goal_id"] == goal.goal_id
    assert control["persistent_cycle"] == 3
    assert control["strategy_recommendation"]["strategy"] == "inspect"
    assert calls == []
    final = result.checkpoint
    assert len(final.progress_snapshot.signals) == 3
    assert final.progress_snapshot.signals[:-1] == saved_checkpoint.progress_snapshot.signals
    assert len(final.strategy_snapshot.experiences) == 3
    assert final.strategy_snapshot.experiences[:-1] == saved_checkpoint.strategy_snapshot.experiences
    assert GoalStore(path).load()[:2] == (final, restored.state)


def test_paused_tool_history_without_authority_or_replay(tmp_path):
    class Lookup:
        async def propose(self, context):
            return CognitiveProposal(action_candidates=(ActionCandidate(
                "lookup", payload={"question": "status"}, required_capabilities=("read",),
            ),))

    path = tmp_path / "paused.json"
    calls = []
    tool = ToolSpec("lookup", "read")
    runtime = GovernedCognitiveRuntime.local(Lookup(), tools=ToolRegistry((tool,)))
    runtime.monitor.register_tool("lookup", lambda question: calls.append(question) or "ok")
    runtime.monitor.allow_tool("local", "lookup")

    def pause(state, step):
        runner.request_pause()
        return False

    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("check", "check status"), is_complete=pause,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    result = asyncio.run(runner.run(max_cycles=2))
    assert result.status == "paused"
    restored, checkpoint = GovernedCognitiveRuntime.restore_local(path, Lookup(), tools=ToolRegistry((tool,)))
    assert checkpoint == result.checkpoint
    assert restored.state.last_action_result == "ok"
    restored.monitor.register_tool("lookup", lambda question: calls.append(question))
    assert not asyncio.run(restored.step()).action_executed
    assert calls == ["status"]


def test_inflight_requires_intervention(saved):
    path, runtime, checkpoint = saved
    runtime.checkpoint_writer(path)(replace(checkpoint, status="running"), runtime.state)
    model = Model()
    with pytest.raises(ValueError, match="manual intervention"):
        GovernedCognitiveRuntime.restore_local(path, model, principal="alice")
    assert model.calls == 0


def test_private_restore_only(saved):
    path, runtime, _ = saved
    with pytest.raises(AccessDenied):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="bob")
    with pytest.raises(TypeError):
        GovernedCognitiveRuntime.local(Model(), initial_state=runtime.state)
    with pytest.raises(TypeError):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice", initial_state=runtime.state)
    with pytest.raises(ValueError, match="geometry"):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice", geometry_embedder=lambda _: (1.,))


@pytest.mark.parametrize("change", [
    "revision", "goal", "ids", "context", "memory", "empty_memory", "observation", "duplicate", "missing",
])
def test_reject_inconsistent_generation(saved, change):
    path, _, _ = saved
    store = GoalStore(path)
    checkpoint, state, data = store.load()
    if change == "revision":
        data["revision"] += 1
    elif change == "goal":
        checkpoint = replace(checkpoint, goal=replace(checkpoint.goal, goal_id="different"))
    elif change == "ids":
        data["record_ids"].reverse()
    elif change == "context":
        data["context"][data["record_ids"][0]] = ("memory_ids", "unknown")
    elif change == "memory":
        state = replace(state, memory=(replace(state.memory[0], content="different"),))
    elif change == "empty_memory":
        state = replace(state, memory=())
    elif change == "duplicate":
        state = replace(state, observations=state.observations * 2)
    elif change == "observation":
        state = replace(state, observations=("different",))
    else:
        data = None
    store.save(checkpoint, state, governance=data)
    with pytest.raises(ValueError):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice")


def test_writer_rejects_stale_state_sharing_and_geometry(saved):
    path, runtime, checkpoint = saved
    state = runtime.state
    asyncio.run(runtime.add_observation("later"))
    with pytest.raises(ValueError, match="revision"):
        runtime.checkpoint_writer(path)(checkpoint, state)
    asyncio.run(runtime.share_in(runtime.record_ids[0]))
    with pytest.raises(ValueError, match="sharing"):
        runtime.checkpoint_writer(path)(checkpoint, runtime.state)
    geometric = GovernedCognitiveRuntime.local(Model(), geometry_embedder=lambda _: (1.,))
    with pytest.raises(ValueError, match="geometry"):
        geometric.checkpoint_writer(path)(checkpoint, geometric.state)
    assert GoalStore(path).load()[0] == checkpoint