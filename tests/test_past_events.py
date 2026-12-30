import asyncio
import copy
import json

import pytest

from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.past_events import MAX_CHARS, MAX_SHOWN, PastEvent, remember
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.prompt_context import render_context
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Model:
    def __init__(self, proposal=None):
        self.seen, self.proposal = [], proposal or CognitiveProposal()

    async def propose(self, context):
        self.seen.append(context)
        return self.proposal


async def fill(runtime, *texts):
    for text in texts:
        await runtime.add_observation(text)


def test_identical_events_are_one_entry_at_the_last_time():
    events = remember((), ["door rang", "fan on", "door rang", {"text": "fan on"}, "door rang"], 10)
    assert events == (PastEvent("fan on", 1, 3, 2), PastEvent("door rang", 0, 4, 3))
    assert remember(events, ["fan on"], 1) == (PastEvent("fan on", 1, 5, 3),)
    assert remember(events, ["x" * (MAX_CHARS + 1), {"kind": "rejected_answer", "text": "no"}, ""], 10) == events


@pytest.mark.parametrize("values", [("", 0, 0), ("a", 2, 1), ("a", 0, 1, 3), ("a", -1, 0), ("a", 0, 0, 0)])
def test_impossible_events_are_refused(values):
    with pytest.raises(ValueError):
        PastEvent(*values)


@pytest.mark.asyncio
async def test_old_observations_are_kept_and_only_matching_ones_shown():
    model = Model()
    runtime = UnifiedCognitiveRuntime(model, max_observations=2)
    await fill(runtime, "Emil left a suitcase", "the boiler tripped", "rain", "the boiler tripped", "wind", "snow")
    assert runtime.state.observations == ("wind", "snow")
    assert [event.text for event in runtime.state.past_events] == [
        "Emil left a suitcase", "rain", "the boiler tripped"]
    await runtime.step("How often did the boiler trip?")
    assert model.seen[-1].state.past_events == (PastEvent("the boiler tripped", 1, 3, 2),)
    assert "- the boiler tripped (2 times)" in render_context(model.seen[-1])
    assert len(runtime.state.past_events) == 3
    await runtime.step("Something else entirely")
    # Cues from the fresh observations are used up; nothing matches now.
    assert model.seen[-1].state.past_events == ()


@pytest.mark.asyncio
async def test_observations_given_to_a_step_and_tool_results_are_kept_too():
    class Yes:
        def authorize(self, state, action):
            return True

    class Tool:
        async def execute(self, action):
            return "tool said hello"

    runtime = UnifiedCognitiveRuntime(
        Model(CognitiveProposal(action_candidates=(ActionCandidate("t"),))),
        max_observations=2, authorizer=Yes(), executor=Tool(), evidence=lambda *_: False,
    )
    await runtime.step("go", observations=("one", "two"))
    await runtime.step("go", observations=("three", "four"))
    assert {event.text for event in runtime.state.past_events} == {"one", "two", "three"}


@pytest.mark.asyncio
async def test_events_never_push_out_memory_and_stay_bounded():
    runtime = UnifiedCognitiveRuntime(Model(), max_observations=1, max_memory=2, max_past_events=5)
    await runtime.add_memory(MemoryRecord(
        "m", MemoryKind.SEMANTIC, "a fact", "test", 1.0, MemoryValidation.PROVISIONAL, 1.0))
    await fill(runtime, *(f"event {index}" for index in range(50)))
    assert [record.record_id for record in runtime.state.memory] == ["m"]
    assert [event.text for event in runtime.state.past_events] == [f"event {index}" for index in range(44, 49)]
    model = Model()
    runtime = UnifiedCognitiveRuntime(model, max_observations=1)
    await fill(runtime, *(f"event {index}" for index in range(50)))
    await runtime.step("event")
    assert len(model.seen[-1].state.past_events) == MAX_SHOWN


@pytest.mark.parametrize("options", [{"max_past_events": 0}, {"retriever": None}])
@pytest.mark.asyncio
async def test_can_be_turned_off(options):
    runtime = UnifiedCognitiveRuntime(Model(), max_observations=1, **options)
    await fill(runtime, "one", "two")
    assert runtime.state.past_events == ()


@pytest.mark.asyncio
async def test_forgetting_an_observation_removes_what_was_kept_of_it():
    runtime = UnifiedCognitiveRuntime(Model(), max_observations=1)
    await fill(runtime, "secret", {"text": "secret"}, "fine", "last")
    await runtime.forget(observations=("secret",))
    assert "secret" not in repr(runtime.state)
    assert [event.text for event in runtime.state.past_events] == ["fine"]


@pytest.mark.asyncio
async def test_token_limit_covers_memories_and_events():
    model = Model()
    runtime = UnifiedCognitiveRuntime(model, max_observations=1, retriever=MemoryRetriever(
        fallback=True, max_content_tokens=5, count_tokens=lambda text: len(text.split())))
    await runtime.add_memory(MemoryRecord(
        "m", MemoryKind.SEMANTIC, "boiler is old", "test", 1.0, MemoryValidation.PROVISIONAL, 1.0))
    await fill(runtime, "boiler rang", "boiler made a very odd noise", "x")
    await runtime.step("boiler?")
    shown = model.seen[-1].state
    assert [r.content for r in shown.memory] == ["boiler is old"]
    assert [event.text for event in shown.past_events] == ["boiler rang"]


def governed_run(path):
    runtime = GovernedCognitiveRuntime.local(Model(), principal="alice", max_observations=2)
    asyncio.run(fill(runtime, "bell rang", {"pressure": 3}, "bell rang", "a", "b"))
    runner = PersistentCognitionRunner(
        runtime, PersistentGoal("g", "watch the bell"), is_complete=lambda *_: False,
        checkpoint_writer=runtime.checkpoint_writer(path),
    )
    asyncio.run(runner.run(max_cycles=1))
    return runtime


def test_past_events_survive_a_restart(tmp_path):
    path = tmp_path / "goal.json"
    before = governed_run(path).state.past_events
    assert before == (PastEvent('{"pressure": 3}', 1, 1), PastEvent("bell rang", 0, 2, 2))
    model = Model()
    restored, _ = GovernedCognitiveRuntime.restore_local(path, model, principal="alice", max_observations=2)
    assert restored.state.past_events == before
    asyncio.run(restored.step("How often did the bell ring?"))
    assert [event.count for event in model.seen[-1].state.past_events] == [2]


@pytest.mark.parametrize("change", [
    {"text": "never observed"}, {"count": 9}, {"first": 5},
])
def test_restore_refuses_invented_events(tmp_path, change):
    path = tmp_path / "goal.json"
    governed_run(path)
    document = json.loads(path.read_text())
    document["state"]["data"]["past_events"]["data"][1]["data"].update(change)
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice", max_observations=2)


def test_older_checkpoints_open_without_past_events(tmp_path):
    path = tmp_path / "goal.json"
    governed_run(path)
    document = json.loads(path.read_text())
    del document["state"]["data"]["past_events"]
    path.write_text(json.dumps(document))
    restored, _ = GovernedCognitiveRuntime.restore_local(path, Model(), principal="alice", max_observations=2)
    assert restored.state.past_events == ()


def test_copying_state_shares_events():
    event = PastEvent("a", 0, 0)
    assert copy.deepcopy(event) is event
