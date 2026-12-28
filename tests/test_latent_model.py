"""The Qwen adapter. Real-model tests are skipped where the weights are absent."""
import asyncio

import pytest

from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.runtime.latent_model import LatentTransformersModel, nearest
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime


def test_nearest_ignores_what_all_addresses_share():
    slots = [LatentSlot("a", (100.0, 1.0, 0.0), (0.0,)), LatentSlot("b", (100.0, 0.0, 1.0), (0.0,))]
    assert nearest(slots, (100.0, 0.1, 0.9)).source == "b"
    assert nearest(slots[:1], (0.0, 0.0, 1.0)).source == "a"
    assert nearest([], (1.0,)) is None


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("transformers")
    try:
        return LatentTransformersModel(max_slots=3, max_new_tokens=5)
    except OSError:
        pytest.skip("model weights are not cached")


def test_answers_after_the_text_has_gone(model):
    async def go():
        runtime = UnifiedCognitiveRuntime(model, max_observations=1)
        for fact in ("Anna's pet is a horse.", "Boris's pet is a snake.", "Clara's pet is a parrot."):
            await runtime.step(observations=[fact])
        assert "Anna" not in str(runtime.state.observations)
        return (await runtime.step("What is Anna's pet?")).proposal.metadata["answer"]

    assert "horse" in asyncio.run(go()).lower()


def test_slots_are_bounded_unique_and_only_read_by_their_encoder(model):
    async def go():
        foreign = LatentState("other", (LatentSlot("x", (1.0,), (1.0,)),))
        runtime = UnifiedCognitiveRuntime(model, initial_state=CognitiveRuntimeState(latent=foreign))
        await runtime.step(observations=["one", "one", "two", {"kind": "rejected_answer", "text": "no"}])
        first = runtime.state.latent
        await runtime.step(observations=["three", "four"])
        return first, runtime.state.latent

    first, final = asyncio.run(go())
    assert first.encoder == model.encoder and len(first.slots) == 2
    assert len(final.slots) == 3 and final.slots[0] == first.slots[1]
