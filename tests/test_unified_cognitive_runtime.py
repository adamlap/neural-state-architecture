import asyncio

import pytest

from nsa.cognition.model import CognitiveProposal
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.core.capabilities import TrustTier
from nsa.runtime.state_contracts import (
    MemoryKind, MemoryRecord, MemoryValidation, PredictionOutcome,
)
from nsa.runtime.unified_runtime import (
    UnifiedCognitiveRuntime,
)
from nsa.runtime import PredictionCalibration as RuntimePredictionCalibration
from nsa import PredictionCalibration as PublicPredictionCalibration


class FakeModel:
    def __init__(self, proposal):
        self.proposal = proposal
        self.contexts = []

    async def propose(self, context):
        self.contexts.append(context)
        return self.proposal


class AllowActions:
    def authorize(self, state, action):
        return action.action_id == "lookup"


class FakeExecutor:
    def __init__(self):
        self.actions = []

    async def execute(self, action):
        self.actions.append(action)
        return {"ok": True}


def test_runtime_commits_soft_cognition_and_exposes_a_detached_state():
    model = FakeModel(CognitiveProposal(
        belief_updates=({"claim": "the sky is blue"},),
        predictions=(Prediction("sunrise", confidence=0.8, metadata={"prediction_id": "p1"}),),
        prediction_errors=({"prediction_id": "old", "error": 0.4},),
        goal_updates=({"goal": "answer accurately"},),
        confidence=0.75,
    ))
    runtime = UnifiedCognitiveRuntime(model, clock=lambda: 10.0)

    result = asyncio.run(runtime.step("answer a question", observations=("user said hello",)))

    assert result.revision_before == 0
    assert result.revision_after == 1
    assert runtime.state.active_task == "answer a question"
    assert runtime.state.beliefs[0]["claim"] == "the sky is blue"
    assert runtime.state.predictions[0].value == "sunrise"
    assert runtime.state.prediction_errors[0]["error"] == 0.4
    assert runtime.state.workspace.revision == 1
    assert runtime.state.uncertainty == pytest.approx(0.25)
    assert runtime.state.self_model.confidence == pytest.approx(0.75)
    assert runtime.state.self_model.uncertainty == pytest.approx(0.25)
    assert runtime.state.self_model.state_revision == 1
    assert runtime.state.self_model.model_id.endswith("FakeModel")
    assert model.contexts[0].state.revision == 0
    assert model.contexts[0].observations == ("user said hello",)

    exposed = runtime.state
    exposed.beliefs[0]["claim"] = "tampered"
    assert runtime.state.beliefs[0]["claim"] == "the sky is blue"


def test_model_action_is_never_executed_without_explicit_authorizer_and_executor():
    proposal = CognitiveProposal(action_candidates=(
        ActionCandidate("dangerous", expected_utility=1.0, risk=0.0),
    ))
    runtime = UnifiedCognitiveRuntime(FakeModel(proposal))
    result = asyncio.run(runtime.step())

    assert result.selected_action.action_id == "dangerous"
    assert not result.action_authorized
    assert not result.action_executed


def test_authorized_action_requires_registered_tool_and_explicit_executor():
    tools = ToolRegistry((ToolSpec(
        name="lookup", capability="read:web", risk=0.1,
        required_trust=TrustTier.T1_INFO_GATHER,
    ),))
    action = ActionCandidate(
        "lookup", payload={"query": "weather"}, expected_utility=0.8,
        required_capabilities=("read:web",),
    )
    executor = FakeExecutor()
    runtime = UnifiedCognitiveRuntime(
        FakeModel(CognitiveProposal(action_candidates=(action,))),
        tools=tools, authorizer=AllowActions(), executor=executor,
    )

    result = asyncio.run(runtime.step())

    assert result.action_authorized
    assert result.action_executed
    assert result.revision_after == 1
    assert len(executor.actions) == 1
    assert executor.actions[0].risk == pytest.approx(0.1)
    assert executor.actions[0].required_capabilities == ("read:web",)
    assert runtime.state.last_action_id == "lookup"
    assert runtime.state.last_action_result == {"ok": True}


def test_registered_tool_rejects_candidate_without_its_capability():
    tools = ToolRegistry((ToolSpec(name="lookup", capability="read:web"),))
    action = ActionCandidate("lookup", required_capabilities=("admin:all",))
    runtime = UnifiedCognitiveRuntime(
        FakeModel(CognitiveProposal(action_candidates=(action,))),
        tools=tools, authorizer=AllowActions(), executor=FakeExecutor(),
    )

    result = asyncio.run(runtime.step())
    assert result.selected_action is None
    assert not result.action_executed


def test_prediction_outcomes_must_reference_a_prediction_in_runtime_state():
    model = FakeModel(CognitiveProposal(predictions=(
        Prediction("expected", metadata={"prediction_id": "p1"}),
    )))
    runtime = UnifiedCognitiveRuntime(model)
    asyncio.run(runtime.step())

    outcome = PredictionOutcome("p1", 11.0, (1.0,), 0.1)
    assert len(asyncio.run(runtime.record_prediction_outcome(outcome)).prediction_outcomes) == 1
    with pytest.raises(KeyError):
        asyncio.run(runtime.record_prediction_outcome(PredictionOutcome("unknown", 12.0, (1.0,), 0.0)))


def test_memory_validation_is_not_granted_by_model_generated_beliefs():
    runtime = UnifiedCognitiveRuntime(FakeModel(CognitiveProposal(
        belief_updates=({"claim": "verified because I say so"},),
    )))
    asyncio.run(runtime.step())
    assert runtime.state.memory == ()

    provisional = MemoryRecord(
        record_id="m1", kind=MemoryKind.EPISODIC, content="observed event",
        source="sensor:1", confidence=0.7, validation=MemoryValidation.PROVISIONAL,
        created_at=1.0, evidence_ids=("event-1",),
    )
    assert asyncio.run(runtime.add_memory(provisional)).memory[0].validation is MemoryValidation.PROVISIONAL
    verified = MemoryRecord(
        record_id="m2", kind=MemoryKind.SEMANTIC, content="supported fact",
        source="human:review", confidence=0.99, validation=MemoryValidation.VERIFIED,
        created_at=2.0, evidence_ids=("document-1",),
    )
    assert len(asyncio.run(runtime.add_memory(verified)).memory) == 2


def test_runtime_serializes_concurrent_steps_and_keeps_revisions_monotonic():
    model = FakeModel(CognitiveProposal(confidence=0.5))
    runtime = UnifiedCognitiveRuntime(model)

    async def run():
        return await asyncio.gather(runtime.step("one"), runtime.step("two"))

    results = asyncio.run(run())
    assert [item.revision_after for item in results] == [1, 2]
    assert runtime.state.revision == 2


def test_prediction_outcomes_update_runtime_owned_predictive_reliability():
    model = FakeModel(CognitiveProposal(predictions=(
        Prediction("first", confidence=0.9, metadata={"prediction_id": "p1"}),
        Prediction("second", confidence=0.6, metadata={"prediction_id": "p2"}),
    )))
    runtime = UnifiedCognitiveRuntime(model)
    asyncio.run(runtime.step())

    first = PredictionOutcome("p1", 10.0, (1.0,), 2.0)
    state = asyncio.run(runtime.record_prediction_outcome(first))
    assert state.prediction_calibration.resolved_count == 1
    assert state.prediction_calibration.mean_error == pytest.approx(2.0)
    assert state.prediction_calibration.recent_error == pytest.approx(2.0)
    assert state.prediction_calibration.reliability == pytest.approx(1.0 / 3.0)
    assert state.self_model.predictive_reliability == pytest.approx(1.0 / 3.0)
    assert state.self_model.resolved_prediction_count == 1
    assert state.prediction_errors[-1] == {
        "prediction_id": "p1",
        "expected": "first",
        "observed": (1.0,),
        "error": 2.0,
        "prediction_confidence": 0.9,
        "observed_at": 10.0,
        "source": "runtime_outcome",
    }

    second = PredictionOutcome("p2", 11.0, (2.0,), 0.5)
    state = asyncio.run(runtime.record_prediction_outcome(second))
    assert state.prediction_calibration.resolved_count == 2
    assert state.prediction_calibration.mean_error == pytest.approx(1.25)
    assert state.prediction_calibration.recent_error == pytest.approx(1.7)
    assert state.prediction_calibration.reliability == pytest.approx(1.0 / 2.25)
    assert state.self_model.resolved_prediction_count == 2

    with pytest.raises(ValueError, match="already has a resolved outcome"):
        asyncio.run(runtime.record_prediction_outcome(second))

    asyncio.run(runtime.step("reflect on prediction accuracy"))
    observed_context = model.contexts[-1]
    assert observed_context.state.prediction_calibration.mean_error == pytest.approx(1.25)
    assert observed_context.state.self_model.predictive_reliability == pytest.approx(1.0 / 2.25)


def test_unresolved_prediction_outcome_does_not_change_reliability():
    runtime = UnifiedCognitiveRuntime(FakeModel(CognitiveProposal(predictions=(
        Prediction("expected", confidence=0.8, metadata={"prediction_id": "p1"}),
    ))))
    asyncio.run(runtime.step())

    state = asyncio.run(runtime.record_prediction_outcome(
        PredictionOutcome("p1", 12.0, (0.0,), 99.0, resolved=False)
    ))
    assert len(state.prediction_outcomes) == 1
    assert state.prediction_calibration.resolved_count == 0
    assert state.prediction_calibration.reliability is None
    assert state.self_model.predictive_reliability is None
    assert state.prediction_errors == ()
    assert state.self_model.state_revision == state.revision

    resolved = asyncio.run(runtime.record_prediction_outcome(
        PredictionOutcome("p1", 13.0, (1.0,), 0.25, resolved=True)
    ))
    assert resolved.prediction_calibration.resolved_count == 1
    assert resolved.prediction_calibration.mean_error == pytest.approx(0.25)
    assert resolved.self_model.predictive_reliability == pytest.approx(0.8)


def test_prediction_calibration_is_exported_from_public_packages():
    assert RuntimePredictionCalibration is PublicPredictionCalibration
    assert RuntimePredictionCalibration().resolved_count == 0


class GatedModel:
    """Blocks inside propose until released."""

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.contexts = []

    async def propose(self, context):
        self.contexts.append(context)
        if len(self.contexts) == 2:
            self.entered.set()
            await self.release.wait()
        return CognitiveProposal(
            predictions=(Prediction("x", metadata={"prediction_id": f"p{len(self.contexts)}"}),),
        )


def test_evidence_recorded_while_the_model_thinks_is_not_blocked_or_lost():
    async def go():
        model = GatedModel()
        runtime = UnifiedCognitiveRuntime(model)
        await runtime.step()
        thinking = asyncio.create_task(runtime.step(observations=("asked",)))
        await model.entered.wait()

        await asyncio.wait_for(runtime.add_observation("arrived"), 1)
        await asyncio.wait_for(
            runtime.record_prediction_outcome(PredictionOutcome("p1", 1.0, (1.0,), 0.3)), 1,
        )
        await asyncio.wait_for(runtime.add_memory(MemoryRecord(
            "m1", MemoryKind.EPISODIC, "seen", "test", 0.5, MemoryValidation.PROVISIONAL, 1.0,
        )), 1)
        model.release.set()
        return model, runtime, await thinking

    model, runtime, result = asyncio.run(go())
    state = runtime.state

    assert model.contexts[1].state.memory == ()
    assert state.observations == ("arrived", "asked")
    assert [item.record_id for item in state.memory] == ["m1"]
    assert state.prediction_calibration.resolved_count == 1
    assert (result.revision_before, result.revision_after, state.revision) == (4, 5, 5)


def test_concurrent_steps_still_run_one_at_a_time():
    async def go():
        model = GatedModel()
        runtime = UnifiedCognitiveRuntime(model)
        await runtime.step()
        first = asyncio.create_task(runtime.step())
        await model.entered.wait()
        second = asyncio.create_task(runtime.step())
        await asyncio.sleep(0)
        waiting = len(model.contexts)
        model.release.set()
        await asyncio.gather(first, second)
        return waiting, model.contexts[2].state.revision, runtime.state.revision

    assert asyncio.run(go()) == (2, 2, 3)
