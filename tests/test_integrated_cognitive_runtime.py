import asyncio

import torch
import pytest

from nsa.cognition.model import CognitiveProposal
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.state_contracts import PredictionOutcome
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.integrated_runtime import IntegratedCognitiveRuntime, IntegratedObservation
from nsa.runtime.operating_runtime import NSAOperatingRuntime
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
