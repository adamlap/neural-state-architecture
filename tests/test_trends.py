"""The core keeps running averages of judgements about what it observes."""
import asyncio
import json
from dataclasses import fields

import pytest

from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.cognition.trends import MAX_SIGNALS, Trend, observe
from nsa.enforcement import PolicyEngine
from nsa.governance import IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.goal_store import _decode, _encode
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.state_contracts import PredictionOutcome
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime


class Model:
    def __init__(self, confidence=0.0, on_step=None, predictions=()):
        self.confidence, self.on_step, self.predictions = confidence, on_step, predictions
        self.shown = []

    async def propose(self, context):
        self.shown.append(context.metadata.get("trends"))
        if self.on_step:
            await self.on_step()
        return CognitiveProposal(confidence=self.confidence, predictions=self.predictions)


class Judge:
    def __init__(self):
        self.seen = []

    def __call__(self, observations):
        self.seen += observations
        return [{"mood": float(item)} for item in observations]


def by_name(state):
    return {trend.name: trend for trend in state.trends}


def test_averages_follow_the_order_of_judgements():
    for half in (1, 2, 5, 20, 100):  # short histories must not read backwards
        up = observe((), [{"mood": v} for v in [-1.0] * half + [1.0] * half])[0]
        down = observe((), [{"mood": v} for v in [1.0] * half + [-1.0] * half])[0]
        assert up.count == 2 * half and up.overall == pytest.approx(0.0)
        assert up.change > 0.2 and down.change < -0.2


@pytest.mark.parametrize("value", [float("nan"), 1.5, -2, True, "good"])
def test_bad_judgements_are_refused(value):
    with pytest.raises(ValueError):
        observe((), [{"mood": value}])


def test_the_number_of_signals_is_bounded():
    with pytest.raises(ValueError):
        observe((), [{f"s{i}": 0.0 for i in range(MAX_SIGNALS + 1)}])


def test_every_observation_is_judged_once_and_shown_in_the_same_step():
    async def go():
        judge, model = Judge(), Model(confidence=0.5)
        runtime = UnifiedCognitiveRuntime(model, appraiser=judge, max_observations=2)
        await runtime.add_observation("1")
        await runtime.step("a", observations=["0", "0"])
        await runtime.step("b")
        return judge.seen, model.shown, by_name(runtime.state)

    seen, shown, trends = asyncio.run(go())
    assert seen == ["1", "0", "0"]
    assert shown[0]["mood"]["count"] == 3 and "confidence" not in shown[0]
    assert shown[1]["confidence"]["recent"] == 0.5
    assert trends["mood"].overall == pytest.approx(1 / 3) and trends["confidence"].count == 2


def test_an_observation_arriving_while_the_model_thinks_waits_for_the_next_step():
    async def go():
        judge = Judge()

        async def arrive():
            if len(judge.seen) == 1:
                await runtime.add_observation("1")

        runtime = UnifiedCognitiveRuntime(Model(on_step=arrive), appraiser=judge)
        await runtime.step("a", observations=["0"])
        first = by_name(runtime.state)["mood"].count
        await runtime.step("b")
        return first, judge.seen, by_name(runtime.state)["mood"].count

    assert asyncio.run(go()) == (1, ["0", "1"], 2)


def test_a_failed_step_does_not_count_its_observations():
    async def go():
        async def fail():
            raise RuntimeError("model down")

        model = Model(on_step=fail)
        runtime = UnifiedCognitiveRuntime(model, appraiser=Judge())
        await runtime.add_observation("1")
        with pytest.raises(RuntimeError):
            await runtime.step("a", observations=["1"])
        before = runtime.state.trends
        model.on_step = None
        await runtime.step("a", observations=["1"])
        return before, by_name(runtime.state)["mood"].count

    assert asyncio.run(go()) == ((), 2)


def test_a_rejected_answer_counts_as_no_confidence():
    async def go():
        runtime = UnifiedCognitiveRuntime(Model(0.9), appraiser=Judge(), evidence=lambda *_: False)
        await runtime.step("a")
        return by_name(runtime.state)["confidence"].overall

    assert asyncio.run(go()) == 0.0


def test_surprise_comes_from_the_errors_the_core_already_tracks():
    async def go():
        model = Model(predictions=(Prediction(value=1.0, confidence=0.5, metadata={"prediction_id": "p"}),))
        runtime = UnifiedCognitiveRuntime(model, appraiser=Judge())
        await runtime.step("a")
        await runtime.record_prediction_outcome(PredictionOutcome("p", 1.0, (0.0,), 0.25))
        model.predictions = ()
        await runtime.step("b")
        return model.shown

    first, second = asyncio.run(go())
    assert "surprise" not in first
    assert second["surprise"] == {"overall": 0.25, "recent": 0.25, "count": 1}


def test_forgetting_clears_the_averages_even_during_a_step():
    async def go(during):
        async def forget():
            await runtime.forget(observations=["1"])

        runtime = UnifiedCognitiveRuntime(Model(on_step=forget if during else None), appraiser=Judge())
        await runtime.step("a", observations=["1", "0"])
        await runtime.add_observation("1")
        await forget()
        return runtime.state.trends, runtime.state.pending_appraisals

    assert asyncio.run(go(False)) == ((), ())
    assert asyncio.run(go(True)) == ((), ())


@pytest.mark.parametrize("judged", [[], [{"confidence": 1.0}], [{"surprise": 1.0}]])
def test_a_misbehaving_appraiser_is_refused(judged):
    runtime = UnifiedCognitiveRuntime(Model(), appraiser=lambda _: judged)
    with pytest.raises(ValueError):
        asyncio.run(runtime.step("a", observations=["1"]))
    assert runtime.state.revision == 0


def test_nothing_changes_without_an_appraiser():
    async def go():
        model = Model(0.5)
        runtime = UnifiedCognitiveRuntime(model)
        await runtime.step("a", observations=["1"])
        return model.shown, runtime.state.trends

    assert asyncio.run(go()) == ([None], ())


def test_averages_survive_a_checkpoint_and_older_ones_still_load():
    state = CognitiveRuntimeState(trends=(Trend("mood", 3, 0.1, 0.2),))
    saved = json.loads(json.dumps(_encode(state)))
    assert _decode(saved) == state
    del saved["data"]["trends"]
    assert _decode(saved).trends == ()
    assert "trends" in {f.name for f in fields(CognitiveRuntimeState)}


def test_the_governed_runtime_keeps_them_and_refuses_them_from_outside():
    async def go():
        registry = IdentityRegistry()
        monitor = ReferenceMonitor(registry, PolicyEngine(NSAPolicy()))
        session = local_session(registry, "a")
        with pytest.raises(TypeError):
            GovernedCognitiveRuntime(monitor, session, Model(), initial_state=CognitiveRuntimeState(
                trends=(Trend("mood", 1, 0.0, 0.0),)))
        runtime = GovernedCognitiveRuntime(monitor, session, Model(), appraiser=Judge())
        await runtime.step("a", observations=["1", "0"])
        return by_name(runtime.state)["mood"]

    assert asyncio.run(go()).count == 2
