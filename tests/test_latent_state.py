"""The core owns latent state: it goes to the model and comes back each step."""
import asyncio
import json

import pytest

from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.cognition.model import CognitiveProposal
from nsa.enforcement import PolicyEngine
from nsa.governance import IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.goal_store import _decode, _encode
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime


def latent(*sources, value=1.0):
    return LatentState("toy", tuple(LatentSlot(s, (value,), ((value, 0.0),)) for s in sources))


class Counter:
    """Adds one slot per step to whatever latent state it is handed."""

    def __init__(self):
        self.seen = []

    async def propose(self, context):
        held = context.state.latent
        self.seen.append(held)
        slots = held.slots if held else ()
        return CognitiveProposal(latent=LatentState("toy", slots + latent(f"s{len(slots)}").slots))


def run(coroutine):
    return asyncio.run(coroutine)


def test_each_step_hands_back_what_the_last_one_wrote():
    async def go():
        model = Counter()
        runtime = UnifiedCognitiveRuntime(model)
        await runtime.step("a")
        await runtime.step("b")
        return model.seen, runtime.state.latent

    seen, final = run(go())
    assert seen == [None, latent("s0")]
    assert [slot.source for slot in final.slots] == ["s0", "s1"]


def test_a_model_without_latent_state_leaves_it_alone():
    class Plain:
        async def propose(self, context):
            return CognitiveProposal()

    async def go():
        runtime = UnifiedCognitiveRuntime(Plain(), initial_state=CognitiveRuntimeState(latent=latent("x")))
        await runtime.step("a")
        return runtime.state.latent

    assert run(go()) == latent("x")


def test_a_rejected_answer_does_not_change_latent_state():
    async def go():
        runtime = UnifiedCognitiveRuntime(Counter(), evidence=lambda proposal, observations: False)
        await runtime.step("a")
        return runtime.state.latent

    assert run(go()) is None


def test_forgetting_anything_clears_latent_state():
    async def go():
        runtime = UnifiedCognitiveRuntime(Counter())
        await runtime.step("a", observations=["secret"])
        await runtime.forget(observations=["secret"])
        return runtime.state.latent

    assert run(go()) is None


def test_a_step_in_flight_cannot_bring_forgotten_content_back():
    async def go():
        class Slow(Counter):
            async def propose(self, context):
                await runtime.forget(observations=["secret"])
                return await super().propose(context)

        runtime = UnifiedCognitiveRuntime(Slow())
        await runtime.add_observation("secret")
        await runtime.step("a")
        return runtime.state.latent

    assert run(go()) is None


def test_latent_state_is_bounded_and_finite():
    async def go():
        await UnifiedCognitiveRuntime(Counter(), max_latent_values=2).step("a")

    with pytest.raises(ValueError, match="max_latent_values"):
        run(go())
    with pytest.raises(ValueError):
        LatentSlot("x", (float("nan"),), ((1.0,),))
    with pytest.raises(ValueError):
        LatentSlot("x", (1.0,), ((1.0,), (1.0, 2.0)))
    with pytest.raises(ValueError):
        latent("x", "x")


def test_latent_state_survives_a_checkpoint_and_old_ones_still_load():
    state = CognitiveRuntimeState(latent=latent("x", value=0.1))
    document = json.loads(json.dumps(_encode(state)))
    assert _decode(document) == state

    del document["data"]["latent"]
    assert _decode(document) == CognitiveRuntimeState()


def test_revoking_shared_memory_clears_what_the_model_kept_of_it():
    async def go():
        monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
        a, b = (GovernedCognitiveRuntime(monitor, local_session(monitor.registry, name), Counter())
                for name in ("a", "b"))
        record = await a.add_memory(MemoryRecord(
            "m", MemoryKind.SEMANTIC, "from a", "user", 0.9, MemoryValidation.PROVISIONAL, 0.0))
        monitor.grant(a.session, a.memory_domain, "b")
        await b.share_in(record)
        await b.step("t")
        before = b.state.latent
        monitor.revoke(a.session, a.memory_domain, "b")
        await b.step("t")
        return before, b.state.latent

    before, after = run(go())
    assert before == after == latent("s0")  # started again from nothing


def test_latent_state_cannot_be_slipped_in_as_an_initial_state():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    with pytest.raises(TypeError, match="content must enter"):
        GovernedCognitiveRuntime(monitor, local_session(monitor.registry, "a"), Counter(),
                                 initial_state=CognitiveRuntimeState(latent=latent("x")))
