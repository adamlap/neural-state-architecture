import asyncio

from nsa import MemoryRetriever
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.allocation import Depth, FixedDepthAllocator
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


def record(record_id, content, validation=MemoryValidation.PROVISIONAL, expires_at=None):
    return MemoryRecord(
        record_id, MemoryKind.SEMANTIC, content, "test", 0.5, validation, 1.0,
        evidence_ids=("e1",), expires_at=expires_at,
    )


class Spy:
    async def propose(self, context):
        self.context = context
        return CognitiveProposal()


def test_ranking_prefers_relevance_then_verification_and_skips_unusable_records():
    memory = (
        record("weak", "the server runs"),
        record("provisional", "server port config"),
        record("verified", "server port config", MemoryValidation.VERIFIED),
        record("rejected", "server port config", MemoryValidation.REJECTED),
        record("expired", "server port config", expires_at=2.0),
        record("unrelated", "bananas are yellow"),
    )

    found = MemoryRetriever().retrieve(memory, ("Which port is the server config?",), now=10.0)

    assert [item.record_id for item in found] == ["verified", "provisional", "weak"]


def test_model_sees_only_retrieved_memory_and_the_decision_records_it():
    model = Spy()
    runtime = UnifiedCognitiveRuntime(
        model, retriever=MemoryRetriever(max_records=1), allocator=FixedDepthAllocator(Depth.FAST),
    )

    async def go():
        await runtime.add_memory(record("port", "the port is 8080"))
        await runtime.add_memory(record("fruit", "bananas are yellow"))
        return await runtime.step("answer", observations=({"text": "what port?"},))

    result = asyncio.run(go())

    assert [item.record_id for item in model.context.state.memory] == ["port"]
    assert result.retrieved_memory_ids == result.decision.retrieved_memory_ids == ("port",)
    assert len(runtime.state.memory) == 2


def test_nothing_is_retrieved_when_nothing_matches_and_default_shows_all():
    async def go(**options):
        model = Spy()
        runtime = UnifiedCognitiveRuntime(model, **options)
        await runtime.add_memory(record("fruit", "bananas are yellow"))
        await runtime.step("deploy")
        return model.context.state.memory

    assert asyncio.run(go(retriever=MemoryRetriever())) == ()
    assert len(asyncio.run(go())) == 1
