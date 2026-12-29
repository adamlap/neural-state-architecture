"""The ready-made evidence check: an answer must appear in a tool's result."""
import asyncio

import pytest

from nsa import AnswerInResults
from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime

TASK = "How many days of notice do staff in the Oslo office give?"
OSLO = {"result": "Staff in the Oslo office give 47 days of notice.\nStaff in the Bergen office give 30 days of notice."}


def check(answer, *observations, task="", **options):
    proposal = CognitiveProposal(predictions=(Prediction(answer),))
    return AnswerInResults(**options).for_task(task)(proposal, observations)


@pytest.mark.parametrize("answer, text, expected", [
    ("47", "The limit is 47 days.", True),
    ("The limit", "the LIMIT is 47", True),
    ("4", "The limit is 47 days.", False),
    ("12", "It costs 12.5 euros.", False),
    ("1200", "It costs 1,200 euros.", True),
    ("Anna Berg", "Anna Smith and Tom Berg", False),
    ("amber-worker", "amber-worker: UNHEALTHY", True),
    ("", "anything", None),
])
def test_the_answer_must_appear_as_whole_words(answer, text, expected):
    assert check(answer, {"result": text}) is expected


def test_only_results_count_unless_told_otherwise():
    assert check("47", "Someone says 47", {"text": "or 47"}, {"kind": "rejected_answer", "text": "47"}) is False
    assert check("47", "Someone says 47", observed=True) is True
    assert check("47", {"kind": "rejected_answer", "text": "47"}, observed=True) is False
    # The question put to a tool was written by the model, so it proves nothing.
    assert check("47", {"question": "is it 47?", "result": "no idea"}) is False


def test_a_value_for_something_else_is_not_support():
    assert check("47", OSLO, task=TASK) is True
    assert check("30", OSLO, task=TASK) is False
    assert check("30", OSLO, task=TASK, named=False) is True


def test_a_record_is_read_as_a_whole():
    rows = {"result": {"rows": [{"office": "Oslo", "days": 47}, {"office": "Bergen", "days": 30}]}}
    assert check("47", rows, task=TASK) is True
    assert check("30", rows, task=TASK) is False


def test_saying_it_is_not_there_needs_a_look():
    other = {"result": "The Oslo office grants 25 holidays."}
    assert check("not stated", task=TASK) is False
    assert check("Not stated.", other, task=TASK) is True
    assert check("not stated", OSLO, task=TASK) is False
    assert check("not stated", OSLO, task=TASK, overlooked=None) is True


def test_it_can_ask_for_a_second_look():
    other = {"result": "The Oslo office grants 25 holidays."}
    assert check("not stated", other, task=TASK, lookups=2) is False
    assert check("not stated", other, other, task=TASK, lookups=2) is True
    assert check("47", OSLO, task=TASK, lookups=2) is True
    with pytest.raises(ValueError):
        AnswerInResults(lookups=0)


def test_the_second_look_finds_what_the_first_search_missed():
    class Reader:
        async def propose(self, context):
            seen = str(context.observations)
            return CognitiveProposal(predictions=(Prediction("47" if "47" in seen else "not stated"),))

    async def run():
        runtime = UnifiedCognitiveRuntime(Reader(), evidence=AnswerInResults(lookups=2))
        verdicts = []
        for page in ({"result": "The Oslo office grants 25 holidays."}, OSLO):
            await runtime.add_observation(page)
            step = await runtime.step(TASK)
            verdicts.append((step.proposal.predictions[0].value, step.supported))
        return verdicts

    assert asyncio.run(run()) == [("not stated", False), ("47", True)]


class Model:
    async def propose(self, context):
        return CognitiveProposal(predictions=(Prediction("47"),))


@pytest.mark.parametrize("build", [UnifiedCognitiveRuntime, GovernedCognitiveRuntime.local])
def test_one_argument_turns_it_on(build):
    runtime = build(Model(), evidence=AnswerInResults())

    async def go():
        first = await runtime.step(TASK)
        await runtime.add_observation({"result": "Staff in the Bergen office give 47 days of notice."})
        second = await runtime.step(TASK)
        await runtime.add_observation(OSLO)
        return first.supported, second.supported, (await runtime.step()).supported  # the task is remembered

    assert asyncio.run(go()) == (False, False, True)
