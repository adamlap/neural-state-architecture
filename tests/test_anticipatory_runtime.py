import asyncio

import pytest

from experiments.anticipatory_cognition_benchmark import evaluate as evaluate_anticipatory_benchmark
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth
from nsa.runtime.seeking import InformationSeeker
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.anticipation import (
    AnticipationState,
    AnticipatoryController,
    encode_runtime_state,
)
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeState,
    UnifiedCognitiveRuntime,
)


class RecordingModel:
    def __init__(self, proposal=None):
        self.proposal = proposal or CognitiveProposal(confidence=0.8)
        self.contexts = []

    async def propose(self, context):
        self.contexts.append(context)
        return self.proposal


def test_default_encoder_is_bounded_and_dimension_stable():
    first = encode_runtime_state(CognitiveRuntimeState())
    second = encode_runtime_state(CognitiveRuntimeState(cycle_count=20, uncertainty=0.3))
    assert len(first) == len(second)
    assert all(0.0 <= value <= 1.0 for value in first + second)


def test_controller_learns_repeated_trajectory_and_detects_divergence():
    controller = AnticipatoryController(
        state_encoder=lambda value: (float(value),),
        history_window=2,
        max_horizon=1,
        max_history=16,
        max_distance=0.01,
        divergence_threshold=0.5,
        minimum_confidence=0.1,
    )
    state = AnticipationState()
    for value in (0, 1, 2, 0, 1):
        state, assessment = controller.assess(value, state)

    assert assessment.forecast == pytest.approx((2.0,), abs=1e-5)
    assert assessment.confidence > 0.99
    assert assessment.recommended_depth == "fast"

    state, surprise = controller.assess(9, state)
    assert surprise.prediction_error == pytest.approx(7.0)
    assert surprise.divergence_score == 1.0
    assert surprise.anomalous
    assert surprise.recommended_depth == "deep"
    assert surprise.information_need is not None
    assert surprise.information_need.urgency == 1.0
    assert state.resolved_predictions == 1


def test_runtime_turns_surprise_into_information_need_and_deeper_reasoning():
    model = RecordingModel()
    deep_model = RecordingModel()
    controller = AnticipatoryController(
        state_encoder=lambda _state: (99.0,),
        history_window=1,
        max_horizon=1,
        max_history=8,
        max_distance=0.01,
        divergence_threshold=0.5,
        minimum_confidence=0.1,
    )
    initial = CognitiveRuntimeState(
        active_task="continue reasoning",
        uncertainty=0.1,
        model_confidence=0.9,
        information_needs=(InformationNeedProposal(
            question="Investigate an unexpected change in NSA's cognitive trajectory.",
            expected_information_gain=0.1,
            urgency=0.2,
        ),),
        anticipation_state=AnticipationState(
            history=((0.0,), (1.0,), (2.0,)),
            pending_prediction=(0.0,),
            pending_confidence=1.0,
        ),
    )
    runtime = UnifiedCognitiveRuntime(
        model,
        initial_state=initial,
        anticipator=controller,
        allocator=AdaptiveDepthAllocator(
            uncertainty_threshold=0.9,
            urgency_threshold=0.7,
            explore_interval=None,
        ),
        deep_model=deep_model,
    )

    result = asyncio.run(runtime.step("continue reasoning"))

    assert result.anticipation is not None
    assert result.anticipation.anomalous
    assert result.decision.depth is Depth.DEEP
    assert result.decision.reason == "urgent information need"
    assert deep_model.contexts[0].metadata["anticipation"]["anomalous"] is True
    assert deep_model.contexts[0].state.anticipation.anomalous
    assert deep_model.contexts[0].state.anticipation_state == AnticipationState()
    assert deep_model.contexts[0].metadata["depth"] == "deep"
    assert model.contexts == []
    assert len(runtime.state.information_needs) == 1
    assert runtime.state.information_needs[0].metadata["source"] == "anticipatory_monitor"
    assert runtime.state.anticipation.anomalous
    # The anticipator cannot authorize or execute an external action.
    assert result.selected_action is None
    assert not result.action_executed

    # The next cycle sees the runtime-generated information need as input.
    asyncio.run(runtime.step("investigate the surprise"))
    assert deep_model.contexts[1].state.information_needs[0].question == (
        runtime.state.information_needs[0].question
    )


def test_anticipation_state_can_be_checkpointed_and_restored():
    controller = AnticipatoryController(
        state_encoder=lambda value: (float(value),),
        history_window=1,
        max_horizon=1,
        max_history=8,
    )
    checkpoint, _ = controller.assess(1, AnticipationState())
    restored, _ = controller.assess(2, checkpoint)
    assert restored.history == ((1.0,), (2.0,))
    assert len(restored.history) <= controller.max_history


def test_controller_rejects_non_finite_or_dimension_changing_states():
    controller = AnticipatoryController(
        state_encoder=lambda value: value,
        history_window=1,
        max_horizon=1,
        max_history=4,
    )
    with pytest.raises(ValueError, match="finite"):
        controller.assess((float("nan"),))
    controller.assess((1.0, 2.0))
    with pytest.raises(ValueError, match="dimension"):
        controller.assess((1.0,))



def test_anticipatory_benchmark_detects_regime_switch_and_escalates_effort():
    metrics = evaluate_anticipatory_benchmark()
    assert metrics["observed_states"] == 64
    assert metrics["resolved_forecasts"] > 0
    assert metrics["switch_anomalies_detected"] >= 1
    # A regime switch can be detected from forecast error without being a
    # nearest-neighbour novelty event; novelty has its own focused unit test.
    assert metrics["anomalies_detected"] >= metrics["switch_anomalies_detected"]
    assert metrics["deep_reasoning_selections"] >= metrics["anomalies_detected"]



def test_task_switch_closes_episode_without_false_divergence():
    class TaskState:
        def __init__(self, active_task, value):
            self.active_task = active_task
            self.value = value

    controller = AnticipatoryController(
        state_encoder=lambda state: (float(state.value),),
        history_window=2,
        max_horizon=1,
        max_history=16,
        max_distance=0.01,
        divergence_threshold=0.5,
        minimum_confidence=0.1,
    )
    state = AnticipationState()
    for value in (0, 1, 2, 0, 1):
        state, assessment = controller.assess(TaskState("task-a", value), state)
    assert assessment.forecast == pytest.approx((2.0,), abs=1e-5)

    state, switched = controller.assess(TaskState("task-b", 99), state)
    assert switched.prediction_error is None
    assert not switched.anomalous
    assert state.episode_key == "task-b"
    assert len(state.episodes) == 1
    assert state.episodes[0][0] == "task-a"



class AllowLookup:
    def authorize(self, state, action):
        return action.action_id == "lookup"


class RecordingExecutor:
    def __init__(self):
        self.actions = []

    async def execute(self, action):
        self.actions.append(action)
        return "evidence retrieved for the unexpected trajectory"


def test_surprise_can_trigger_governed_information_gathering():
    fast_model = RecordingModel()
    deep_model = RecordingModel()
    executor = RecordingExecutor()
    controller = AnticipatoryController(
        state_encoder=lambda _state: (99.0,),
        history_window=1,
        max_horizon=1,
        max_history=8,
        max_distance=0.01,
        divergence_threshold=0.5,
        minimum_confidence=0.1,
        information_capabilities=("read:web",),
    )
    initial = CognitiveRuntimeState(
        active_task="continue reasoning",
        uncertainty=0.1,
        model_confidence=0.9,
        anticipation_state=AnticipationState(
            history=((0.0,), (1.0,), (2.0,)),
            pending_prediction=(0.0,),
            pending_confidence=1.0,
        ),
    )
    runtime = UnifiedCognitiveRuntime(
        fast_model,
        initial_state=initial,
        anticipator=controller,
        allocator=AdaptiveDepthAllocator(explore_interval=None),
        deep_model=deep_model,
        tools=ToolRegistry((ToolSpec(name="lookup", capability="read:web"),)),
        seeker=InformationSeeker(min_gain=0.5, min_urgency=0.7),
        authorizer=AllowLookup(),
        executor=executor,
    )

    result = asyncio.run(runtime.step("continue reasoning"))

    assert result.anticipation.anomalous
    assert result.sought_question is not None
    assert result.selected_action.action_id == "lookup"
    assert result.action_authorized
    assert result.action_executed
    assert len(executor.actions) == 1
    assert runtime.state.information_needs == ()
    assert runtime.state.observations[-1]["kind"] == "information"
    assert "evidence retrieved" in runtime.state.observations[-1]["text"]



def test_controller_exposes_multiple_forecast_horizons():
    controller = AnticipatoryController(
        state_encoder=lambda value: (float(value),),
        history_window=2,
        max_horizon=2,
        max_history=16,
        max_distance=0.01,
        minimum_confidence=0.1,
    )
    state = AnticipationState()
    for value in (0, 1, 2, 3, 0, 1):
        state, assessment = controller.assess(value, state)

    assert assessment.forecast == pytest.approx((2.0,), abs=1e-5)
    assert assessment.longer_forecast == pytest.approx((3.0,), abs=1e-5)
    assert assessment.alternatives



def test_forgetting_source_evidence_clears_derived_trajectory_history():
    initial = CognitiveRuntimeState(
        anticipation_state=AnticipationState(
            history=((0.1,), (0.2,)),
            episodes=(("research", ((0.0,), (0.1,), (0.2,))),),
            episode_key="research",
            pending_prediction=(0.3,),
            pending_confidence=0.9,
            resolved_predictions=4,
        ),
    )
    runtime = UnifiedCognitiveRuntime(RecordingModel(), initial_state=initial)

    state = asyncio.run(runtime.forget(observations=("source observation",)))

    assert state.anticipation_state == AnticipationState()
    assert state.anticipation is None



def test_completed_task_episode_archive_is_bounded():
    class TaskState:
        def __init__(self, active_task, value):
            self.active_task = active_task
            self.value = value

    controller = AnticipatoryController(
        state_encoder=lambda state: (float(state.value),),
        history_window=1,
        max_horizon=1,
        max_history=4,
        max_episodes=1,
        max_distance=0.01,
    )
    state = AnticipationState()
    for task in ("task-a", "task-b", "task-c"):
        for value in (0, 1, 0, 1):
            state, _ = controller.assess(TaskState(task, value), state)

    assert len(state.episodes) == 1
    assert state.episodes[0][0] == "task-b"
    assert len(state.history) == controller.max_history



class RecordingRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, memory, query, now):
        self.queries.append(tuple(query))
        return ()


def test_anticipatory_information_need_drives_next_cycle_memory_retrieval():
    retriever = RecordingRetriever()
    controller = AnticipatoryController(
        state_encoder=lambda _state: (99.0,),
        history_window=1,
        max_horizon=1,
        max_history=8,
        max_distance=0.01,
        divergence_threshold=0.5,
        minimum_confidence=0.1,
    )
    initial = CognitiveRuntimeState(
        active_task="research",
        anticipation_state=AnticipationState(
            history=((0.0,), (1.0,), (2.0,)),
            pending_prediction=(0.0,),
            pending_confidence=1.0,
        ),
    )
    runtime = UnifiedCognitiveRuntime(
        RecordingModel(),
        initial_state=initial,
        anticipator=controller,
        retriever=retriever,
    )

    asyncio.run(runtime.step("research"))
    asyncio.run(runtime.step("research"))

    question = "Investigate an unexpected change in NSA's cognitive trajectory."
    assert question not in retriever.queries[0]
    assert question in retriever.queries[1]



def test_unfamiliar_trajectory_triggers_information_need_without_prior_forecast():
    controller = AnticipatoryController(
        state_encoder=lambda value: (float(value),),
        history_window=1,
        max_horizon=1,
        max_history=16,
        max_distance=0.01,
        minimum_patterns=3,
        divergence_threshold=100.0,
        minimum_confidence=0.1,
    )
    prior = AnticipationState(
        history=((0.0,), (1.0,), (0.0,), (1.0,), (100.0,)),
        episode_key="",
    )

    state, assessment = controller.assess(101, prior)

    assert assessment.prediction_error is None
    assert assessment.used_fallback
    assert assessment.novel_trajectory
    assert assessment.anomalous
    assert assessment.nearest_distance > controller.max_distance
    assert assessment.information_need is not None
    assert assessment.information_need.metadata["trigger"] == "novel_trajectory"
    assert state.last_divergence_score > 0.0
