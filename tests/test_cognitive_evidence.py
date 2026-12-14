import asyncio

from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Claims:
    """Always answers "db" with full confidence."""

    async def propose(self, context):
        return CognitiveProposal(
            belief_updates=({"claim": "db is broken"},),
            predictions=(Prediction("db", metadata={"prediction_id": f"p{context.state.revision}"}),),
            confidence=1.0,
        )


def supported(proposal, observations):
    return any(proposal.predictions[0].value in str(item) for item in observations)


def test_unsupported_answer_is_not_committed_and_deepens_the_next_step():
    runtime = UnifiedCognitiveRuntime(
        Claims(), evidence=supported, allocator=AdaptiveDepthAllocator(explore_interval=None),
    )

    async def go():
        first = await runtime.step()
        rejected = runtime.state
        second = await runtime.step()
        third = await runtime.step(observations=("db: UNHEALTHY",))
        return first, rejected, second, third

    first, rejected, second, third = asyncio.run(go())

    assert first.supported is False
    assert rejected.beliefs == () and rejected.predictions == ()
    assert rejected.uncertainty == 1.0
    assert rejected.observations[-1]["kind"] == "rejected_answer"
    assert second.decision.reason == "previous answer lacked evidence"
    assert second.decision.depth is Depth.DEEP
    assert third.supported is True
    assert runtime.state.beliefs == ({"claim": "db is broken"},)


def test_rejection_notice_does_not_count_as_evidence():
    runtime = UnifiedCognitiveRuntime(Claims(), evidence=supported)

    async def go():
        return [await runtime.step() for _ in range(3)]

    assert [step.supported for step in asyncio.run(go())] == [False, False, False]


def test_no_check_leaves_support_unknown():
    assert asyncio.run(UnifiedCognitiveRuntime(Claims()).step()).supported is None
