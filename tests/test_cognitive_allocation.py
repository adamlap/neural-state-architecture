import asyncio

import pytest

from nsa import AdaptiveDepthAllocator as PublicAllocator
from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.runtime.allocation import (
    AdaptiveDepthAllocator, AllocationInputs, Depth, FixedDepthAllocator, StrategyPerformance,
)
from nsa.runtime.state_contracts import PredictionOutcome
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Model:
    """Returns a fresh prediction id each call."""

    def __init__(self, name, *, confidence=0.9, urgency=None):
        self.name = name
        self.confidence = confidence
        self.urgency = urgency
        self.depths = []

    async def propose(self, context):
        self.depths.append(context.metadata.get("depth"))
        needs = () if self.urgency is None else (InformationNeedProposal("what now?", urgency=self.urgency),)
        return CognitiveProposal(
            predictions=(Prediction("x", metadata={"prediction_id": f"{self.name}-{len(self.depths)}"}),),
            information_needs=needs,
            confidence=self.confidence,
        )


def inputs(*, uncertainty=0.0, urgency=0.0, count=0, fast=None, deep=None):
    return AllocationInputs(
        uncertainty, urgency, count,
        StrategyPerformance(Depth.FAST, resolved_count=0 if fast is None else 5, recent_error=fast),
        StrategyPerformance(Depth.DEEP, resolved_count=0 if deep is None else 5, recent_error=deep),
    )


@pytest.mark.parametrize("kwargs, expected", [
    ({"uncertainty": 0.9}, Depth.DEEP),
    ({"uncertainty": 0.1}, Depth.FAST),
    ({"uncertainty": 0.1, "urgency": 0.9}, Depth.DEEP),
    ({"uncertainty": 0.9, "fast": 0.2, "deep": 0.2}, Depth.FAST),
    ({"uncertainty": 0.1, "fast": 0.9, "deep": 0.1}, Depth.DEEP),
    ({"uncertainty": 0.9, "count": 9}, Depth.FAST),
    ({"urgency": 0.9, "count": 9}, Depth.DEEP),
])
def test_adaptive_policy(kwargs, expected):
    assert AdaptiveDepthAllocator().decide(inputs(**kwargs))[0] is expected


def test_runtime_routes_between_models_and_records_cost():
    fast, deep = Model("fast"), Model("deep")
    ticks = iter((0.0, 2.0, 10.0, 10.5))
    runtime = UnifiedCognitiveRuntime(
        fast, deep_model=deep, allocator=PublicAllocator(), timer=lambda: next(ticks),
    )

    first = asyncio.run(runtime.step("task"))   # no history: maximum uncertainty
    second = asyncio.run(runtime.step("task"))  # deep model reported high confidence

    assert (first.decision.depth, second.decision.depth) == (Depth.DEEP, Depth.FAST)
    assert (deep.depths, fast.depths) == (["deep"], ["fast"])
    state = runtime.state
    assert state.decision_count == 2
    assert state.deep_performance.mean_cost_seconds == 2.0
    assert state.fast_performance.mean_cost_seconds == 0.5


def test_outcomes_are_credited_to_the_decision_that_predicted_them():
    fast, deep = Model("fast"), Model("deep")
    runtime = UnifiedCognitiveRuntime(fast, deep_model=deep, allocator=AdaptiveDepthAllocator())

    async def run():
        await runtime.step()
        await runtime.step()
        await runtime.record_prediction_outcome(PredictionOutcome("deep-1", 1.0, (1.0,), 0.4))
        await runtime.step()

    asyncio.run(run())
    state = runtime.state
    assert state.decisions[0].errors == (0.4,)
    assert state.decisions[1].errors == ()
    assert state.deep_performance.recent_error == 0.4
    assert state.fast_performance.resolved_count == 0


def test_urgent_need_from_last_step_deepens_the_next():
    fast, deep = Model("fast"), Model("deep", urgency=0.9)
    runtime = UnifiedCognitiveRuntime(fast, deep_model=deep, allocator=AdaptiveDepthAllocator())

    async def run():
        await runtime.step()
        return await runtime.step()

    assert asyncio.run(run()).decision.reason == "urgent information need"


def test_without_allocator_nothing_is_recorded():
    model = Model("only")
    runtime = UnifiedCognitiveRuntime(model)
    result = asyncio.run(runtime.step())

    assert result.decision is None
    assert runtime.state.decisions == ()
    assert model.depths == [None]


def test_fixed_baseline_and_bounded_ledger():
    runtime = UnifiedCognitiveRuntime(Model("m"), allocator=FixedDepthAllocator(Depth.DEEP), max_decisions=2)

    async def run():
        for _ in range(3):
            await runtime.step()

    asyncio.run(run())
    assert len(runtime.state.decisions) == 2
    assert runtime.state.decision_count == 3


def test_deep_model_without_allocator_is_rejected():
    with pytest.raises(ValueError):
        UnifiedCognitiveRuntime(Model("a"), deep_model=Model("b"))


class Sampler:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.samples = []
        self.predictions = ()

    async def propose(self, context):
        self.samples.append(context.metadata.get("sample"))
        return CognitiveProposal(
            rationale=self.answers.pop(0), confidence=1.0, predictions=self.predictions,
        )


@pytest.mark.parametrize("short_circuit", [False, True])
@pytest.mark.parametrize("fast_answers, depth, committed", [
    (("4", "4"), Depth.FAST, "4"),
    (("4", "5"), Depth.DEEP, "deep"),
    (("", ""), Depth.DEEP, "deep"),
])
def test_fast_agreement_decides_depth_despite_full_confidence(fast_answers, depth, committed, short_circuit):
    fast, deep = Sampler(*fast_answers), Sampler("deep")
    runtime = UnifiedCognitiveRuntime(
        fast, deep_model=deep, allocator=AdaptiveDepthAllocator(),
        agreement=lambda proposal: proposal.rationale or None,
        short_circuit_agreement=short_circuit,
    )

    result = asyncio.run(runtime.step())

    assert result.decision.depth is depth
    assert result.proposal.rationale == committed
    assert result.decision.disagreement == float(depth is Depth.DEEP)
    assert fast.samples == ([0] if short_circuit and not fast_answers[0] else [0, 1])
    assert deep.samples == ([None] if depth is Depth.DEEP else [])


def test_agreement_requires_an_allocator():
    with pytest.raises(ValueError):
        UnifiedCognitiveRuntime(Model("a"), agreement=lambda proposal: 1)
    with pytest.raises(ValueError, match="requires agreement"):
        UnifiedCognitiveRuntime(Model("a"), short_circuit_agreement=True)


def test_wrong_agreed_answers_make_agreement_untrusted():
    fast, deep = Sampler(*["4"] * 6), Sampler("deep")
    runtime = UnifiedCognitiveRuntime(
        fast, deep_model=deep,
        allocator=AdaptiveDepthAllocator(min_samples=2, explore_interval=None),
        agreement=lambda proposal: proposal.rationale,
    )

    async def go():
        depths = []
        for index in range(3):
            fast.answers[:2] = ["4", "4"]
            prediction = (Prediction("4", metadata={"prediction_id": f"q{index}"}),)
            fast.predictions = prediction
            result = await runtime.step()
            depths.append((result.decision.depth, result.decision.reason))
            if result.decision.depth is Depth.FAST:
                await runtime.record_prediction_outcome(PredictionOutcome(f"q{index}", 1.0, (0.0,), 1.0))
        return depths

    depths = asyncio.run(go())

    assert [item[0] for item in depths] == [Depth.FAST, Depth.FAST, Depth.DEEP]
    assert depths[-1][1] == "agreed fast answers have been wrong"
    assert runtime.state.agreed_performance.resolved_count == 2
