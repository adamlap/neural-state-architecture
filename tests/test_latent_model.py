"""The Qwen adapter. Real-model tests are skipped where the weights are absent."""
import asyncio

import pytest

from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.runtime.latent_model import LatentTransformersModel, nearest
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime


def test_nearest_ignores_what_all_addresses_share():
    slots = [LatentSlot("a", (100.0, 1.0, 0.0), ((0.0,),)), LatentSlot("b", (100.0, 0.0, 1.0), ((0.0,),))]
    assert nearest(slots, (100.0, 0.1, 0.9)).source == "b"
    assert nearest(slots[:1], (0.0, 0.0, 1.0)).source == "a"
    assert nearest([], (1.0,)) is None


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("transformers")
    try:
        return LatentTransformersModel(max_slots=3, max_new_tokens=8)
    except OSError:
        pytest.skip("model weights are not cached")


@pytest.mark.parametrize("fact", ["{0}'s pet is a {1}.", "{0}'s pet is a {1}, we were told."])
def test_answers_after_the_text_has_gone(model, fact):
    async def go():
        runtime = UnifiedCognitiveRuntime(model, max_observations=1)
        for fact_text in (("Anna", "horse"), ("Boris", "snake"), ("Clara", "parrot")):
            await runtime.step(observations=[fact.format(*fact_text)])
        assert "Anna" not in str(runtime.state.observations)
        return (await runtime.step("What is Anna's pet?")).proposal.metadata["answer"]

    assert "horse" in asyncio.run(go()).lower()


def test_slots_are_bounded_unique_and_only_read_by_their_encoder(model):
    async def go():
        foreign = LatentState("other", (LatentSlot("x", (1.0,), ((1.0,),)),))
        runtime = UnifiedCognitiveRuntime(model, initial_state=CognitiveRuntimeState(latent=foreign))
        await runtime.step(observations=["one", "one", "two", {"kind": "rejected_answer", "text": "no"}])
        first = runtime.state.latent
        await runtime.step(observations=["three", "four"])
        return first, runtime.state.latent

    first, final = asyncio.run(go())
    assert first.encoder == model.encoder and len(first.slots) == 2
    assert len(final.slots) == 3 and final.slots[0] == first.slots[1]


def test_a_long_observation_and_the_total_are_capped(model):
    slots = model._remember((), ["word " * 100])
    assert len(slots[0].contents) == model.max_vectors
    limit, model.max_values = model.max_values, slots[0].size + 1
    try:
        assert [s.source for s in model._remember(slots, ["short"])] != [slots[0].source]
        assert len(model._remember(slots, ["short"])) == 1
    finally:
        model.max_values = limit


def test_judges_mood_and_keeps_its_average(model):
    good, bad, empty = model.judge(["The staff went out of their way for us.", "The soup was cold.", " "])
    assert -1.0 <= bad["mood"] < good["mood"] <= 1.0 and empty == {}

    async def go():
        runtime = UnifiedCognitiveRuntime(model, appraiser=model.judge)
        await runtime.step(observations=["The soup was cold.", "The staff ignored us."])
        await runtime.step(observations=["The room was spotless."])
        return runtime.state.trends[0]

    mood = asyncio.run(go())
    assert mood.name == "mood" and mood.count == 3


def test_the_averages_change_the_answer(model):
    async def go(texts):
        runtime = UnifiedCognitiveRuntime(model, appraiser=model.judge)
        await runtime.step(observations=texts)
        step = await runtime.step("Over time, are things getting better or worse?")
        return step.proposal.metadata["answer"].lower()

    sad, glad = ["The soup was cold.", "The staff ignored us."], ["The room was spotless.", "The soup was delicious."]
    assert asyncio.run(go(sad + glad)).startswith("better")
    assert asyncio.run(go(glad + sad)).startswith("wors")


def test_the_averages_are_mentioned_only_when_asked_about(model, monkeypatch):
    said = []
    answer = model._answer
    monkeypatch.setattr(model, "_answer", lambda q, slot, trends="": said.append(trends) or answer(q, slot, trends))

    async def go():
        runtime = UnifiedCognitiveRuntime(model)  # no configuration needed
        await runtime.step(observations=["The soup was cold.", "The room was spotless."])
        for question in ("What was cold?", "Is it getting better?", "How is your confidence?"):
            await runtime.step(question)

    asyncio.run(go())
    assert said[0] == "" and "mood is rising" in said[1] and "confidence" in said[2]
