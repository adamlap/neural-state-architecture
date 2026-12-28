import asyncio
from dataclasses import replace

import pytest
import torch

from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cce import CanonicalCCERuntime, TickInput
from nsa.core.state import CanonicalState, HardState
from nsa.cognition.model import CognitiveProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.canonical_feedback import CanonicalCognitiveFeedback
from nsa.runtime.integrated_runtime import IntegratedCognitiveRuntime, IntegratedObservation
from nsa.runtime.operating_runtime import NSAOperatingRuntime
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.goal_store import GoalStore
from nsa.runtime.state_contracts import PredictionOutcome
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime
from nsa.sensory.signals import Modality, NeuralSignal


class InspectingModel:
    def __init__(self):
        self.contexts = []

    async def propose(self, context):
        self.contexts.append(context)
        return CognitiveProposal(
            belief_updates=({"kind": "sensory_seen", "count": len(context.observations)},),
            confidence=0.8,
        )


def signal(source, values, timestamp):
    return NeuralSignal(
        source=source,
        modality=Modality.VISION,
        values=tuple(values),
        timestamp=timestamp,
        salience=0.9,
    )


def test_governed_ingest_is_bounded_owned_and_idle_without_a_task():
    model = InspectingModel()
    cognition = GovernedCognitiveRuntime.local(model, max_observations=1)
    sensory = NSAOperatingRuntime(PersistentCognitiveState(4), batch_size=1)
    runtime = IntegratedCognitiveRuntime(sensory, cognition)
    batch = [signal("camera", [0.2], 1.0)]
    with pytest.raises(ValueError, match="batch_size"):
        asyncio.run(runtime.step(batch * 2))
    with pytest.raises(ValueError, match="system"):
        asyncio.run(runtime.step(batch, system="override"))
    assert sensory.snapshot().update_count == 0
    assert asyncio.run(runtime.step([])).cognition is None
    assert cognition.record_ids == []
    assert asyncio.run(runtime.step(batch)).cognition is None
    (record_id,) = cognition.record_ids
    assert cognition.monitor.provenance(cognition.session, record_id)["integrity"] == "untrusted"
    provenance = cognition.monitor.provenance(cognition.session, record_id)
    assert set(provenance["owners"]) == {"local"}
    assert provenance["kind"] == "original"
    admitted = cognition.monitor.read(cognition.session, record_id)
    assert isinstance(admitted, IntegratedObservation)
    assert admitted.cce_state.update_count == 1
    asyncio.run(runtime.step([signal("camera", [0.4], 2.0)], task=" "))
    snapshot = runtime.snapshot()
    (latest,) = snapshot["cognitive"].observations
    assert latest.cce_state.update_count == snapshot["continuous"].update_count == 2
    assert snapshot["cognitive"].revision == 2
    assert model.contexts == []


@pytest.mark.asyncio
async def test_governed_read_requires_task_and_grant_while_intake_remains_responsive():
    entered = asyncio.Event()
    release = asyncio.Event()
    tool = ToolSpec("status", "read")
    calls = []
    seen = []

    class ScriptedRead:
        async def propose(self, context):
            seen.append(tuple(
                item.signal.timestamp
                for batch in context.observations
                for item in batch.sensory.sensory.observations
            ))
            entered.set()
            await release.wait()
            return CognitiveProposal(action_candidates=(
                ActionCandidate(payload={}, **tool.to_action_defaults()),
            ))

    cognition = GovernedCognitiveRuntime.local(ScriptedRead(), tools=ToolRegistry((tool,)))
    cognition.monitor.register_tool("status", lambda: calls.append("read") or "ready")
    runtime = IntegratedCognitiveRuntime(NSAOperatingRuntime(PersistentCognitiveState(4)), cognition)
    pending = asyncio.create_task(runtime.step([
        signal("camera", [0.2], 1.0), signal("camera", [0.3], 2.0),
    ], task="read status"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        intake = await asyncio.wait_for(runtime.step([signal("camera", [0.4], 3.0)]), timeout=2)
        assert intake.cognition is None
    finally:
        release.set()
        denied = await pending
    assert not denied.cognition.action_executed
    assert denied.cognition.revision_after == cognition.state.revision
    assert any(entry.kind == "access" and entry.data["operation"] == "authorize"
               and not entry.data["allowed"] for entry in cognition.monitor.audit.entries)
    cognition.monitor.allow_tool("local", "status")
    assert (await runtime.step([signal("camera", [0.5], 4.0)])).cognition is None
    assert (await runtime.step([])).cognition is None
    assert calls == []
    granted = await runtime.step([], task="read status")
    assert granted.cognition.action_executed and granted.cognition.action_result == "ready"
    assert calls == ["read"]
    assert seen == [(1.0, 2.0), (1.0, 2.0, 3.0, 4.0)]
    assert runtime.snapshot()["cognitive"].revision == granted.cognition.revision_after


@pytest.mark.asyncio
async def test_persistent_binding_requires_same_governed_instance_and_valid_budgets():
    model = InspectingModel()
    cognition = GovernedCognitiveRuntime.local(model)
    sensory = NSAOperatingRuntime(PersistentCognitiveState(4))
    runner = PersistentCognitionRunner(
        cognition, PersistentGoal("inspect", "inspect"), is_complete=lambda *_: False,
    )
    with pytest.raises(RuntimeError, match="no persistent runner"):
        await IntegratedCognitiveRuntime(sensory, cognition).run_persistent(
            max_cycles=1, max_duration_seconds=10,
        )
    with pytest.raises(TypeError, match="governed"):
        IntegratedCognitiveRuntime(sensory, UnifiedCognitiveRuntime(model), persistent_runner=runner)
    other = GovernedCognitiveRuntime.local(model)
    with pytest.raises(ValueError, match="same governed runtime"):
        IntegratedCognitiveRuntime(sensory, other, persistent_runner=runner)
    runtime = IntegratedCognitiveRuntime(sensory, cognition, persistent_runner=runner)
    with pytest.raises(TypeError, match="boolean"):
        await runtime.run_persistent(max_cycles=True, max_duration_seconds=10)
    for cycles, duration in [(0, 1), (1, float("inf")), (1, 0)]:
        with pytest.raises(ValueError):
            await runtime.run_persistent(max_cycles=cycles, max_duration_seconds=duration)
    runner.runtime = other
    with pytest.raises(RuntimeError, match="no longer shares"):
        await runtime.run_persistent(max_cycles=1, max_duration_seconds=10)
    assert runner.checkpoint.status == "ready" and not model.contexts


@pytest.mark.asyncio
async def test_persistent_operator_run_shares_intake_without_a_second_writer():
    entered = asyncio.Event()
    release = asyncio.Event()
    seen = []
    calls = []
    tool = ToolSpec("status", "read")

    class ReadStatus:
        async def propose(self, context):
            seen.append(tuple(batch.cce_state.update_count for batch in context.observations))
            entered.set()
            await release.wait()
            return CognitiveProposal(action_candidates=(
                ActionCandidate(payload={}, **tool.to_action_defaults()),
            ))

    cognition = GovernedCognitiveRuntime.local(ReadStatus(), tools=ToolRegistry((tool,)))
    cognition.monitor.register_tool("status", lambda: calls.append("read") or "ready")
    runner = PersistentCognitionRunner(
        cognition, PersistentGoal("status", "read status"), is_complete=lambda *_: False,
    )
    runtime = IntegratedCognitiveRuntime(
        NSAOperatingRuntime(PersistentCognitiveState(4)), cognition, persistent_runner=runner,
    )
    batch = [signal("camera", [0.2], 1.0)]
    with pytest.raises(ValueError, match="run_persistent"):
        await runtime.step(batch, task="read status")
    assert (await runtime.step(batch)).cognition is None
    assert not seen and not calls
    pending = asyncio.create_task(runtime.run_persistent(max_cycles=2, max_duration_seconds=30))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        with pytest.raises(RuntimeError, match="already running"):
            await runtime.run_persistent(max_cycles=1, max_duration_seconds=30)
        intake = await asyncio.wait_for(runtime.step([signal("camera", [0.4], 2.0)]), timeout=2)
        assert intake.cognition is None and not calls
    finally:
        release.set()
        result = await pending
    assert result.status == "budget_exhausted" and result.cycles_run == 2
    assert result.checkpoint.last_revision == runtime.snapshot()["cognitive"].revision
    assert not result.last_step.action_executed
    cognition.monitor.allow_tool("local", "status")
    assert (await runtime.step([signal("camera", [0.5], 3.0)])).cognition is None
    assert seen == [(1,), (1, 2)]
    assert not calls
    resumed = await runtime.run_persistent(max_cycles=1, max_duration_seconds=30)
    assert resumed.total_cycles == 3 and resumed.last_step.action_executed
    assert seen[-1] == (1, 2, 3) and calls == ["read"]


@pytest.mark.asyncio
async def test_persistent_sensor_evidence_survives_local_restart(tmp_path):
    path = tmp_path / "sensor.json"
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    runner = PersistentCognitionRunner(
        cognition, PersistentGoal("sensor", "observe"), is_complete=lambda state, step: False,
        checkpoint_writer=cognition.checkpoint_writer(path),
    )
    integrated = IntegratedCognitiveRuntime(
        NSAOperatingRuntime(PersistentCognitiveState(4)), cognition, persistent_runner=runner,
    )
    await integrated.step([signal("camera", [0.2], 1.0)])
    result = await integrated.run_persistent(max_cycles=1, max_duration_seconds=10)
    assert result.status == "budget_exhausted"
    restored, checkpoint = GovernedCognitiveRuntime.restore_local(path, InspectingModel())
    assert checkpoint.last_revision == restored.state.revision
    assert restored.state.observations == cognition.state.observations
    evidence, = restored.state.observations
    assert evidence["signals"][0]["values"] == (0.2,)
    assert evidence["selected"] == (("camera", 0, 1.0),)


def test_integrated_runtime_connects_local_sensation_to_global_cognition():
    state = PersistentCognitiveState(8)
    sensory = NSAOperatingRuntime(state, attention_capacity=1)
    model = InspectingModel()
    cognition = UnifiedCognitiveRuntime(model, clock=lambda: 10.0)
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    result = asyncio.run(runtime.step(
        [
            signal("camera", [0.1, 0.2], 1.0),
            signal("camera", [0.8, 0.9], 2.0),
            signal("microphone", [0.3, 0.4, 0.5], 1.5),
        ],
        task="understand the scene",
        dt=0.1,
    ))

    assert len(result.sensory.sensory.observations) == 3
    assert len(result.sensory.sensory.attention) == 3
    assert len(result.sensory.feedback) == 1
    assert result.sensory.feedback[0].accepted
    assert result.cognition.revision_after == 1

    observed = model.contexts[0].observations[0]
    assert isinstance(observed, IntegratedObservation)
    assert len(observed.sensory.sensory.observations) == 3
    assert len(observed.regions) == 2
    assert observed.cce_state.update_count == 1
    assert torch.equal(observed.cce_state.working, runtime.snapshot()["continuous"].working)
    assert runtime.cognition.state.active_task == "understand the scene"


def test_integrated_runtime_keeps_sensory_and_cognitive_state_owners_distinct():
    state = PersistentCognitiveState(4)
    sensory = NSAOperatingRuntime(state)
    model = InspectingModel()
    cognition = UnifiedCognitiveRuntime(model)
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    asyncio.run(runtime.step([signal("camera", [0.2], 1.0)], dt=0.1))

    assert sensory.snapshot().update_count == 1
    assert cognition.state.revision == 1
    assert cognition.state.memory == ()



class SourcePredictiveModel:
    def __init__(self):
        self.calls = 0

    async def propose(self, context):
        self.calls += 1
        if self.calls == 1:
            return CognitiveProposal(predictions=(
                Prediction(
                    "camera movement",
                    confidence=0.8,
                    metadata={"prediction_id": "camera-p1", "source": "camera"},
                ),
            ))
        return CognitiveProposal(confidence=0.8)


def test_prediction_failures_reallocate_integrated_attention_to_that_source():
    state = PersistentCognitiveState(8)
    sensory = NSAOperatingRuntime(state, attention_capacity=1)
    cognition = UnifiedCognitiveRuntime(SourcePredictiveModel())
    runtime = IntegratedCognitiveRuntime(
        sensory, cognition, predictive_attention_weight=0.2
    )

    # Establish both local sensory regions with equally predictable signals.
    asyncio.run(runtime.step([
        signal("microphone", [0.2, 0.3], 1.0),
        signal("camera", [0.4, 0.5], 1.0),
    ], dt=0.1))

    # The environment reports that the camera prediction was substantially wrong.
    calibrated = asyncio.run(cognition.record_prediction_outcome(
        PredictionOutcome("camera-p1", 2.0, (0.9,), 3.0)
    ))
    assert calibrated.self_model.regional_predictive_reliability == (
        ("camera", pytest.approx(0.25)),
    )

    # Equal, repeated observations have comparable local novelty. The source
    # with a poor predictive track record receives extra global attention.
    result = asyncio.run(runtime.step([
        signal("microphone", [0.2, 0.3], 2.0),
        signal("camera", [0.4, 0.5], 2.0),
    ], dt=0.1))
    selected = [
        item.candidate.signal.source
        for item in result.sensory.sensory.attention
        if item.selected
    ]
    assert selected == ["camera"]
    assert cognition.state.self_model.regional_predictive_reliability == calibrated.self_model.regional_predictive_reliability



@pytest.mark.asyncio
async def test_versioned_snapshot_exposes_independent_monotonic_revision_domains():
    cognition = UnifiedCognitiveRuntime(InspectingModel())
    sensory = NSAOperatingRuntime(PersistentCognitiveState(4))
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    initial = runtime.versioned_snapshot()
    assert initial.schema == "nsa.integrated-runtime.snapshot.v1"
    assert (initial.revision.sensory, initial.revision.cognitive) == (0, 0)

    # A cognitive-only update advances no sensory state.
    await cognition.add_observation({"source": "external", "value": "context"})
    after_cognitive_only = runtime.versioned_snapshot()
    assert after_cognitive_only.revision.sensory == 0
    assert after_cognitive_only.revision.cognitive == 1

    intake = await runtime.step([signal("camera", [0.2], 1.0)], task="inspect")
    after_intake = runtime.versioned_snapshot()
    assert intake.cognition is not None
    assert after_intake.revision.sensory == 1
    assert after_intake.revision.cognitive == 2

    await runtime.step([signal("camera", [0.4], 2.0)])
    after_second = runtime.versioned_snapshot()
    assert after_second.revision.sensory == 2
    assert after_second.revision.cognitive == 3
    assert after_second.revision.sensory > after_intake.revision.sensory
    assert after_second.revision.cognitive > after_intake.revision.cognitive


@pytest.mark.asyncio
async def test_integrated_runtime_close_is_graceful_idempotent_and_terminal():
    sensory = NSAOperatingRuntime(PersistentCognitiveState(4))
    cognition = UnifiedCognitiveRuntime(InspectingModel())
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    await runtime.close()
    await runtime.close()

    assert runtime.closed is True
    assert sensory.lifecycle.value == "stopped"
    with pytest.raises(RuntimeError, match="closing or closed"):
        await runtime.step([signal("camera", [0.2], 1.0)])


@pytest.mark.asyncio
async def test_close_waits_for_inflight_cognition_and_rejects_new_operations():
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingModel:
        async def propose(self, context):
            entered.set()
            await release.wait()
            return CognitiveProposal(confidence=0.7)

    sensory = NSAOperatingRuntime(PersistentCognitiveState(4))
    cognition = GovernedCognitiveRuntime.local(BlockingModel())
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    in_flight = asyncio.create_task(runtime.step(
        [signal("camera", [0.2], 1.0)], task="inspect",
    ))
    await asyncio.wait_for(entered.wait(), timeout=2)

    closing = asyncio.create_task(runtime.close())
    await asyncio.sleep(0)
    assert not closing.done()
    with pytest.raises(RuntimeError, match="closing or closed"):
        await runtime.step([signal("camera", [0.4], 2.0)])

    release.set()
    await in_flight
    await closing
    assert runtime.closed is True
    assert sensory.lifecycle.value == "stopped"


@pytest.mark.asyncio
async def test_integrated_versioned_snapshot_tracks_canonical_cce_revision():
    canonical = CanonicalCCERuntime(CanonicalState())
    writer = CanonicalCognitiveFeedback(canonical, dimension=4)
    sensory = NSAOperatingRuntime(None, canonical_feedback=writer)
    cognition = UnifiedCognitiveRuntime(InspectingModel())
    runtime = IntegratedCognitiveRuntime(sensory, cognition)

    await runtime.step([signal("camera", [0.2, 0.4], 1.0)], task="inspect")
    snapshot = runtime.versioned_snapshot()

    assert snapshot.schema == "nsa.integrated-runtime.snapshot.v2"
    assert snapshot.revision.sensory == 1
    assert snapshot.revision.canonical_cce == canonical.state.step == 1
    assert snapshot.canonical_state.cognitive.update_count == 1
    assert snapshot.continuous.update_count == 1
    observation = cognition.state.observations[-1]
    assert observation.canonical_revision == canonical.state.step
    evidence = observation.checkpoint_evidence()
    assert evidence["schema"] == "nsa.sensory-evidence.v2"
    assert evidence["canonical_revision"] == canonical.state.step
    await runtime.close()


def test_integrated_factory_reuses_existing_canonical_cce_without_shadow_state():
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = UnifiedCognitiveRuntime(InspectingModel())
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    assert runtime.canonical_cce is canonical
    assert runtime.sensory.state is None
    assert runtime.sensory.canonical_feedback.runtime is canonical

    class Agent:
        canonical_cce = canonical

    from_agent = IntegratedCognitiveRuntime.from_agent(
        Agent(), cognition, cognitive_dimension=4,
    )
    assert from_agent.canonical_cce is canonical
    assert from_agent.sensory.state is None

    with pytest.raises(ValueError, match="cannot override"):
        IntegratedCognitiveRuntime.from_canonical_cce(
            canonical, cognition, cognitive_dimension=4,
            operating_options={"state": PersistentCognitiveState(4)},
        )
    with pytest.raises(TypeError, match="canonical_cce"):
        IntegratedCognitiveRuntime.from_agent(object(), cognition, cognitive_dimension=4)


def test_integrated_checkpoint_writer_atomically_binds_canonical_sensory_and_goal_state(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=str(tmp_path / "integrated-goal.json"),
    )

    runner.checkpoint_writer(runner.checkpoint, cognition.state)
    checkpoint, state, governance = GoalStore(tmp_path / "integrated-goal.json").load()
    manifest = governance["integrated"]

    assert checkpoint == runner.checkpoint
    assert state == cognition.state
    assert manifest["schema"] == "nsa.integrated-runtime.checkpoint.v1"
    assert manifest["canonical_revision"] == canonical.state.step == 0
    assert manifest["canonical_digest"] == manifest["trajectory_head_digest"]
    assert manifest["trajectory_length"] == 1
    assert manifest["sensory_update_count"] == 0
    assert manifest["cognitive_revision"] == cognition.state.revision
    assert manifest["sensory"]["schema"] == "nsa.operating-runtime.checkpoint.v1"


def test_integrated_checkpoint_fails_closed_with_pending_canonical_intake(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=str(tmp_path / "pending.json"),
    )
    canonical.submit(TickInput(
        observation={"pending": True},
    ))

    with pytest.raises(RuntimeError, match="canonical CCE has pending or uncertain intake"):
        runner.checkpoint_writer(runner.checkpoint, cognition.state)


def test_integrated_checkpoint_restore_reconstructs_all_quiescent_domains(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "restore.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    runner.checkpoint_writer(runner.checkpoint, cognition.state)

    restored, checkpoint = IntegratedCognitiveRuntime.restore_local(
        path,
        InspectingModel(),
        is_complete=lambda *_: False,
    )
    assert checkpoint == runner.checkpoint
    assert restored.canonical_cce.state == canonical.state
    assert restored.sensory.state is None
    assert restored.sensory.snapshot().update_count == 0
    assert restored._persistent_runner.checkpoint == checkpoint
    asyncio.run(restored.close())

    one_shot, one_shot_checkpoint = IntegratedCognitiveRuntime.restore_local(
        path,
        InspectingModel(),
        is_complete=lambda *_: False,
        attach_persistent_runner=False,
    )
    assert one_shot_checkpoint == checkpoint
    assert one_shot._persistent_runner is None
    async def exercise_one_shot():
        result = await one_shot.step([], task="answer one-shot question")
        assert result.cognition is not None
        await one_shot.close()

    asyncio.run(exercise_one_shot())


def test_integrated_restore_requires_canonical_history_and_rejects_running_goal(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "history.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    canonical.tick(TickInput(observation={"committed": True}))
    runner.checkpoint_writer(runner.checkpoint, cognition.state)

    restored_from_snapshot, _ = IntegratedCognitiveRuntime.restore_local(
        path, InspectingModel(), is_complete=lambda *_: False,
    )
    assert len(restored_from_snapshot.canonical_cce.trajectory.records) == len(canonical.trajectory.records)
    assert restored_from_snapshot.canonical_cce.trajectory.latest.state_digest == canonical.trajectory.latest.state_digest
    asyncio.run(restored_from_snapshot.close())

    restored, _ = IntegratedCognitiveRuntime.restore_local(
        path,
        InspectingModel(),
        is_complete=lambda *_: False,
        canonical_cce=canonical,
    )
    asyncio.run(restored.close())

    running_checkpoint = replace(runner.checkpoint, status="running")
    runner.checkpoint_writer(running_checkpoint, cognition.state)
    with pytest.raises(ValueError, match="running checkpoint"):
        IntegratedCognitiveRuntime.restore_local(
            path, InspectingModel(), is_complete=lambda *_: False,
            canonical_cce=canonical,
        )


def test_integrated_restore_never_rehydrates_hard_authority_from_checkpoint(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState(
        hard=HardState(authorizations=frozenset({"read"}), license_tier=1),
    ))
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "authority.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    runner.checkpoint_writer(runner.checkpoint, cognition.state)

    with pytest.raises(ValueError, match="hard-state authority is not restored"):
        IntegratedCognitiveRuntime.restore_local(
            path, InspectingModel(), is_complete=lambda *_: False,
        )
    restored, _ = IntegratedCognitiveRuntime.restore_local(
        path,
        InspectingModel(),
        is_complete=lambda *_: False,
        canonical_cce=canonical,
    )
    assert restored.canonical_cce.state.hard.authorizations == frozenset({"read"})
    asyncio.run(restored.close())


@pytest.mark.asyncio
async def test_text_observation_uses_sensory_substrate_and_governed_workspace():
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=8,
    )

    await runtime.observe_text("voice-like sound in the upper room", source="sensor")

    assert runtime.sensory.sensory.events_processed == 1
    assert runtime.sensory.sensory.region_snapshots()[0].modality == "text"
    assert "sensor" in canonical.state.provenance.sources
    assert "voice-like sound in the upper room" in cognition.state.observations
    assert runtime.lines_for("was there a voice?", 3) == ["voice-like sound in the upper room"]
    await runtime.close()


def test_integrated_checkpoint_atomically_persists_versioned_application_domain(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "application.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("assistant", "preserve application state"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    application = {
        "schema": "nsa.sensory-assistant.application.v1",
        "episodes": [{"label": "person appeared", "count": 2}],
        "counters": {"questions_answered": 3},
    }
    runner.checkpoint_writer = runtime.checkpoint_writer(
        path, application_snapshot=lambda: application,
    )

    runner.checkpoint_writer(runner.checkpoint, cognition.state)
    restored, checkpoint = IntegratedCognitiveRuntime.restore_local(
        path, InspectingModel(), is_complete=lambda *_: False,
    )

    assert checkpoint == runner.checkpoint
    assert restored.application_checkpoint_state == application
    assert restored.application_checkpoint_state is not application
    asyncio.run(restored.close())


def test_integrated_application_checkpoint_rejects_non_json_and_unversioned_payload(tmp_path):
    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "invalid-application.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("assistant", "preserve application state"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    for payload in (
        {"episodes": []},
        {"schema": "nsa.test.v1", "invalid": float("nan")},
        {"schema": "nsa.test.v1", "invalid": object()},
    ):
        runner.checkpoint_writer = runtime.checkpoint_writer(
            path, application_snapshot=lambda payload=payload: payload,
        )
        with pytest.raises(ValueError, match="application snapshot"):
            runner.checkpoint_writer(runner.checkpoint, cognition.state)


def test_integrated_restore_rejects_explicit_null_application_payload(tmp_path):
    import json

    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = tmp_path / "null-application.json"
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("assistant", "preserve application state"),
        is_complete=lambda *_: False,
        checkpoint_path=str(path),
    )
    runner.checkpoint_writer = runtime.checkpoint_writer(
        str(path),
        application_snapshot=lambda: {"schema": "nsa.sensory-assistant.application.v1"},
    )
    runner.checkpoint_writer(runner.checkpoint, cognition.state)

    document = json.loads(path.read_text(encoding="utf-8"))
    document["governance"]["data"]["integrated"]["data"]["application"] = None
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="application checkpoint"):
        IntegratedCognitiveRuntime.restore_local(
            str(path), InspectingModel(), is_complete=lambda *_: False,
        )


def test_integrated_checkpoint_rejects_tampered_embedded_canonical_trajectory(tmp_path):
    from nsa.runtime.goal_store import GoalStore

    canonical = CanonicalCCERuntime(CanonicalState())
    cognition = GovernedCognitiveRuntime.local(InspectingModel())
    path = str(tmp_path / "tampered-trajectory.json")
    runtime = IntegratedCognitiveRuntime.from_canonical_cce(
        canonical, cognition, cognitive_dimension=4,
    )
    runner = runtime.create_persistent_runner(
        PersistentGoal("inspect", "inspect"),
        is_complete=lambda *_: False,
        checkpoint_path=path,
    )
    canonical.tick(TickInput(observation={"first": True}))
    canonical.tick(TickInput(observation={"second": True}))
    runner.checkpoint_writer(runner.checkpoint, cognition.state)

    checkpoint, state, governance = GoalStore(path).load()
    trajectory = governance["integrated"]["canonical_trajectory"]
    trajectory["records"][-1]["state_digest"] = "0" * 64
    GoalStore(path).save(checkpoint, state, governance=governance)

    with pytest.raises(ValueError, match="trajectory"):
        IntegratedCognitiveRuntime.restore_local(
            path, InspectingModel(), is_complete=lambda *_: False,
        )
