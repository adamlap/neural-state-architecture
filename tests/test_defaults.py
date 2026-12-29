"""What a runtime does when nothing is configured, and how to turn each part off."""
import asyncio

import pytest

from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

RECORDS = tuple(
    MemoryRecord(f"m{i}", MemoryKind.SEMANTIC, f"The {name} service listens on port {4000 + i}.", "ops", 0.9,
                 MemoryValidation.VERIFIED, float(i), evidence_ids=("e",))
    for i, name in enumerate(("billing", "mailer", "search", "queue", "cache", "gateway", "audit", "chat", "pricing"))
)


class Model:
    def __init__(self):
        self.memory = None

    async def propose(self, context):
        self.memory = [record.record_id for record in context.state.memory]
        return CognitiveProposal(goal_updates=({"goal": "same"},))


class JudgingModel(Model):
    def judge(self, observations):
        return [{"mood": 1.0} for _ in observations]


def shown(task, **options):
    model = Model()
    runtime = UnifiedCognitiveRuntime(model, initial_state=CognitiveRuntimeState(memory=RECORDS), **options)
    asyncio.run(runtime.step(task))
    return model.memory


def test_only_the_relevant_memories_are_shown():
    found = shown("Which port does the mailer service use?")
    assert found[0] == "m1" and len(found) == 5


def test_linked_retrieval_shows_a_memory_that_another_points_to():
    facts = ("Anna works in the Oslo office.", "Lunch in Oslo is mostly soup.",
             "Boris works in the Turin office.", "Lunch in Turin is mostly rice.")
    records = tuple(MemoryRecord(f"f{i}", MemoryKind.SEMANTIC, text, "notes", 0.9, MemoryValidation.VERIFIED,
                                 float(i), evidence_ids=("e",)) for i, text in enumerate(facts))
    model = Model()
    runtime = UnifiedCognitiveRuntime(model, initial_state=CognitiveRuntimeState(memory=records),
                                      retriever=MemoryRetriever(linked=True, fallback=True))
    asyncio.run(runtime.step("What does Anna usually eat?"))
    assert model.memory[0] == "f0" and "f1" in model.memory


@pytest.mark.parametrize("task", ["Where do I send letters?", "Which port do outgoing letters use?"])
def test_weak_matches_keep_the_latest_records_within_budget(task):
    assert shown(task) == [record.record_id for record in RECORDS[-5:]]
    assert shown(task, retriever=MemoryRetriever(fallback=True, max_records=2)) == ["m7", "m8"]


def test_a_retriever_of_your_own_keeps_its_limit():
    assert shown("Where do I send letters?", retriever=MemoryRetriever()) == []


def test_rejected_memories_stay_hidden_when_falling_back():
    from dataclasses import replace

    bad = replace(RECORDS[0], validation=MemoryValidation.REJECTED)
    assert MemoryRetriever(fallback=True).retrieve((bad, RECORDS[1]), ["hello"], 0.0) == (RECORDS[1],)


def test_a_close_embedding_match_prevents_the_fallback():
    def embed(texts):
        return [[1.0, 0.0] if "letters" in t or "mailer" in t else [0.0, 1.0] for t in texts]

    found = MemoryRetriever(embed=embed, fallback=True).retrieve(RECORDS, ["Where do letters go?"], 0.0)
    assert [r.record_id for r in found] == ["m1"]


def test_repeated_goals_merge_and_a_models_own_judge_is_used():
    async def go(**options):
        runtime = UnifiedCognitiveRuntime(JudgingModel(), **options)
        await runtime.step("a", observations=["x"])
        await runtime.step("b")
        return len(runtime.state.goals), [t.name for t in runtime.state.trends]

    assert asyncio.run(go()) == (1, ["mood"])
    assert asyncio.run(go(focus=None, appraiser=None)) == (2, [])


def test_each_part_can_be_turned_off():
    assert len(shown("Which port does the mailer service use?", retriever=None)) == len(RECORDS)


def test_the_governed_runtime_has_the_same_defaults():
    runtime = GovernedCognitiveRuntime.local(JudgingModel())._runtime
    assert runtime.retriever.fallback and runtime.focus is not None and runtime.appraiser is not None
