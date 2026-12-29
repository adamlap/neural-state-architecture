import asyncio

import pytest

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


@pytest.mark.parametrize("linked", [False, True])
def test_fallback_and_ranking_share_record_tokens(monkeypatch, linked):
    from nsa.runtime import retrieval

    original = retrieval.terms
    calls = []

    def counted(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(retrieval, "terms", counted)
    memory = tuple(record(str(index), f"service node{index}") for index in range(10))
    query = "where is node7"
    found = MemoryRetriever(fallback=True, linked=linked).retrieve(memory, (query,), now=10.0)
    assert found[0] == memory[7]
    assert sorted(calls) == sorted([query, *(item.content for item in memory)])


def test_linked_retrieval_follows_a_rare_shared_word_only_when_enabled():
    memory = (
        record("link", "checkout service depends on billing service"),
        *(record(f"noise{i}", f"team{i} service depends on part{i}") for i in range(8)),
        record("target", "billing service depends on amber"),
        record("rejected", "billing service depends on coral", MemoryValidation.REJECTED),
        record("expired", "billing service depends on ivory", expires_at=2.0),
    )
    query = ("why is the checkout service failing",)

    plain = MemoryRetriever(max_records=3).retrieve(memory, query, now=10.0)
    linked = MemoryRetriever(max_records=3, linked=True).retrieve(memory, query, now=10.0)

    assert "target" not in [item.record_id for item in plain]
    assert [item.record_id for item in linked][:2] == ["link", "target"]
    assert not {"rejected", "expired"} & {item.record_id for item in linked}


def test_linked_retrieval_without_a_rare_query_word_keeps_the_plain_order():
    memory = tuple(record(f"r{i}", f"service depends on part{i}") for i in range(8))
    query = ("which service depends",)

    assert MemoryRetriever(linked=True).retrieve(memory, query, 10.0) == (
        MemoryRetriever().retrieve(memory, query, 10.0)
    )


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


class Concepts:
    """A toy embedder: one axis for billing ideas, one for everything else."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [[1.0, 0.0] if ("billing" in text or "invoicing" in text) else [0.0, 1.0] for text in texts]


def test_embedding_finds_a_paraphrase_that_words_miss_and_embeds_records_once():
    memory = (record("billing", "the billing port is 8080"), record("fruit", "bananas are yellow"))
    concepts = Concepts()
    retriever = MemoryRetriever(embed=concepts)

    assert MemoryRetriever().retrieve(memory, ("invoicing",), now=1.0) == ()
    for _ in range(2):
        found = retriever.retrieve(memory, ("invoicing",), now=1.0)
        assert [item.record_id for item in found] == ["billing"]
    assert [len(call) for call in concepts.calls] == [3, 1]


@pytest.mark.parametrize("embed", [
    lambda texts: [],
    lambda texts: [[float("nan")] for _ in texts],
    lambda texts: [[1.0] * (index + 1) for index in range(len(texts))],
])
def test_malformed_embeddings_are_rejected(embed):
    with pytest.raises(ValueError):
        MemoryRetriever(embed=embed).retrieve((record("a", "x y"),), ("x",), now=1.0)
