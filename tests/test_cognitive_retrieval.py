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


@pytest.mark.asyncio
async def test_default_recall_copies_only_selected_records(monkeypatch):
    from dataclasses import replace

    from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime

    runtime = UnifiedCognitiveRuntime(Spy())
    for index in range(10):
        await runtime.add_memory(record(str(index), f"station{index}"))
    copied = []

    def track(item, memo):
        copied.append(item.record_id)
        return replace(item)

    monkeypatch.setattr(MemoryRecord, "__deepcopy__", track, raising=False)
    await runtime.step("station1")
    assert copied == ["1"]


class Spy:
    async def propose(self, context):
        self.context = context
        return CognitiveProposal()


@pytest.mark.asyncio
@pytest.mark.parametrize("governed", [True, False])
@pytest.mark.parametrize("inline", [True, False])
async def test_fresh_observation_guides_retrieval_once(governed, inline):
    from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime

    model = Spy()
    runtime = GovernedCognitiveRuntime.local(model) if governed else UnifiedCognitiveRuntime(model)
    for index in range(10):
        await runtime.add_memory(record(str(index), f"node{index} service region west"))
    if not inline:
        await runtime.add_observation("node1")
    step = await runtime.step("diagnose", observations=("node1",) if inline else ())
    assert step.retrieved_memory_ids == ("1",)
    assert model.context.observations == ("node1",)
    assert (await runtime.step("diagnose")).retrieved_memory_ids == ("5", "6", "7", "8", "9")


@pytest.mark.asyncio
async def test_private_revisions_share_memory_but_public_data_is_detached():
    runtime = UnifiedCognitiveRuntime(Spy())
    await runtime.add_memory(record("a", "alpha"))
    owned = runtime._state.memory
    source = {"text": "alpha", "values": [1]}
    snapshot = await runtime.add_observation(source)
    source["values"].append(2)
    snapshot.observations[0]["values"].append(3)
    assert runtime._state.memory is owned
    assert snapshot.memory[0] is not owned[0]
    assert runtime.state.observations[0]["values"] == [1]


@pytest.mark.asyncio
async def test_evidence_during_inference_survives_eviction_and_forgetting():
    class Incoming(Spy):
        async def propose(self, context):
            if not hasattr(self, "context"):
                await runtime.add_observation("discard")
                await runtime.add_observation("node2")
            return await super().propose(context)

    runtime = UnifiedCognitiveRuntime(Incoming(), max_observations=2)
    for index in range(10):
        await runtime.add_memory(record(str(index), f"node{index}"))
    await runtime.add_observation("node1")
    assert (await runtime.step("diagnose")).retrieved_memory_ids == ("1",)
    await runtime.forget(observations=("discard",))
    assert (await runtime.step("diagnose")).retrieved_memory_ids == ("2",)
    assert not runtime.state.pending_retrieval


@pytest.mark.parametrize("linked", [True, False])
def test_content_budget_skips_large_facts_without_truncating(linked):
    memory = (record("a", "node1"), record("b", "node1 beta"), record("c", "node1 beta gamma delta"))
    retriever = MemoryRetriever(fallback=True, linked=linked, max_content_tokens=3,
                                count_tokens=lambda text: len(text.split()))
    for query in ("node1 beta gamma", "missing"):
        found = retriever.retrieve(memory, (query,), now=1.0)
        assert {item.record_id for item in found} == {"a", "b"}
        assert all(item in memory for item in found)
    assert retriever.retrieve(memory, ("missing",), now=1.0) == memory[:2]


def test_content_budget_validates_counter_and_allows_zero():
    memory = (record("a", "alpha"),)
    assert not MemoryRetriever(max_content_tokens=0, count_tokens=len).retrieve(memory, ("alpha",), 1.0)
    with pytest.raises(ValueError, match="count_tokens"):
        MemoryRetriever(max_content_tokens=1)
    with pytest.raises(ValueError, match="nonnegative"):
        MemoryRetriever(max_content_tokens=1, count_tokens=lambda _: -1).retrieve(memory, ("alpha",), 1.0)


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


VECTORS = {
    "where do we keep the ladder?": (1.0, 0.0), "the steps are in the shed": (0.9, 0.44),
    "we said where the meeting is and what we do with the keep list": (0.0, 1.0),
    "part qx77 fits the pump": (0.0, 1.0), "which pump takes qx77?": (0.6, 0.8), "the shed is locked": (0.5, 0.87),
}


def by_meaning(**options):
    return MemoryRetriever(embed=lambda texts: [VECTORS[text.casefold()] for text in texts], by_meaning=True, **options)


def test_by_meaning_is_not_outweighed_by_everyday_words():
    chatter = record("chatter", "we said where the meeting is and what we do with the keep list")
    answer = record("answer", "The steps are in the shed")
    question = ["Where do we keep the ladder?"]
    plain = MemoryRetriever(max_records=1, embed=by_meaning().embed)
    assert [r.record_id for r in plain.retrieve([chatter, answer], question, 2.0)] == ["chatter"]
    assert [r.record_id for r in by_meaning(max_records=1).retrieve([chatter, answer], question, 2.0)] == ["answer"]


def test_by_meaning_keeps_the_last_place_for_a_rare_word():
    memory = [record("steps", "The steps are in the shed"), record("shed", "The shed is locked"),
              record("part", "Part QX77 fits the pump")]
    VECTORS["qx77?"] = (1.0, 0.0)
    found = by_meaning(max_records=2).retrieve(memory, ["QX77?"], 2.0)
    assert [r.record_id for r in found] == ["steps", "part"]


def test_by_meaning_never_returns_rejected_or_expired_records():
    memory = [record("rejected", "The steps are in the shed", MemoryValidation.REJECTED),
              record("expired", "The shed is locked", expires_at=1.0)]
    assert by_meaning().retrieve(memory, ["Where do we keep the ladder?"], 2.0) == ()


def test_by_meaning_needs_an_embedder():
    with pytest.raises(ValueError):
        MemoryRetriever(by_meaning=True)
    with pytest.raises(ValueError):
        by_meaning(linked=True)
