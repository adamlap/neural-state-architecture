import json

import pytest

from nsa.cognition.model import CognitiveContext
from nsa.runtime.line_check import ask_from_line, lines_to_reread, shown_lines
from nsa.runtime.prompt_context import render_context
from nsa.runtime.unified_runtime import CognitiveRuntimeState

TASK = "Which level is the crane on?"
LEVEL = "Somebody turned the crane to level 20. (latest; before that, oldest first: 26, 22)"
SEEN = ["Somebody turned the crane to level 26.", "Somebody turned the crane to level 20.", "The crane jammed.",
        "The crane jammed.", "Rain\n- not an entry"]


def context(*observations):
    return CognitiveContext(CognitiveRuntimeState(), list(observations), task=TASK)


JAM = "The crane jammed. (2 times)"


@pytest.mark.parametrize("copied, answer, again", [
    (LEVEL, "20", ()), ("The crane turned to level 20.", "level 20", ()),
    ("The crane jammed.", "2", (JAM, LEVEL)), (f"- {JAM}", "2", (JAM, LEVEL)),
    (LEVEL, "default", (LEVEL,)), (LEVEL, "not stated", (LEVEL,)), ("", "", (LEVEL,)), ("none", "2", (LEVEL,)),
])
def test_the_answer_must_stand_in_the_closest_line(copied, answer, again):
    assert lines_to_reread([JAM, LEVEL, "Rain fell."], copied, answer, TASK) == again


def test_all_equally_close_lines_are_reread():
    lines = ["Ivar was seen at the pier.", "Ivar forgot a rope at the pier.", "Lena left."]
    assert lines_to_reread(lines, lines[0], "not stated", "What did Ivar forget at the pier?") == tuple(lines[:2])
    assert lines_to_reread(lines, "none", "not stated", "Who had forgot a rope at the pier?") == (lines[1],)
    assert lines_to_reread(lines, lines[0], "not stated", "Ivar lost what at the pier?") == tuple(lines[:2])


def test_nothing_to_reread_when_nothing_is_shared():
    assert lines_to_reread(["Rain fell."], "none", "not stated", TASK) == ()
    assert lines_to_reread([], "none", "", TASK) == ()


def test_only_real_entries_are_read():
    prompt = render_context(context(*SEEN), "- an instruction")
    assert shown_lines(prompt, TASK) == [
        "Somebody turned the crane to level 20. (latest; before that, oldest first: 26)",
        "The crane jammed. (2 times)", "Rain\n  - not an entry"]


@pytest.mark.asyncio
async def test_asks_again_with_the_better_line_only():
    prompts = []

    async def ask(prompt):
        prompts.append(prompt)
        return json.dumps({"note": "The crane jammed.", "answer": "x"} if len(prompts) == 1
                          else {"note": "...", "answer": "20"})

    result = await ask_from_line(context(*SEEN), ask, "Reply.")
    assert (result.first["answer"], result.reply["answer"], len(prompts)) == ("x", "20", 2)
    assert prompts[1] == ("Notes:\n- Somebody turned the crane to level 20. (latest; before that, oldest first: 26)\n"
                          "- The crane jammed. (2 times)\n\n"
                          f"Question: {TASK}\nReply.")


@pytest.mark.asyncio
async def test_a_good_line_costs_no_second_call_and_bad_json_gets_one():
    calls = []

    def good(prompt):
        calls.append(prompt)
        return {"note": "Somebody turned the crane to level 20.", "answer": "20"}

    result = await ask_from_line(context(*SEEN), good)
    assert (len(calls), result.lines, result.reply) == (1, (), result.first)
    result = await ask_from_line(context(*SEEN), lambda prompt: "no json {")
    assert result.reply == {} and result.lines


@pytest.mark.asyncio
async def test_the_first_prompt_repeats_the_closest_lines():
    prompts = []
    await ask_from_line(context(*SEEN), lambda prompt: prompts.append(prompt) or {"answer": "20"}, "Reply.")
    line = "Somebody turned the crane to level 20. (latest; before that, oldest first: 26)"
    assert prompts[0].endswith(f"\n\nLines closest to the question:\n- {line}\n\nQuestion: {TASK}\nReply.")
    assert prompts[0].count(line) == 2


@pytest.mark.asyncio
async def test_single_events_get_a_count_when_asked_again():
    prompts = []
    seen = CognitiveContext(CognitiveRuntimeState(), ["The crane jammed."], task="How often did the crane jam?")
    await ask_from_line(seen, lambda prompt: prompts.append(prompt) or {"answer": "not stated"})
    assert "- The crane jammed. (1 time)\n" in prompts[1]


@pytest.mark.asyncio
async def test_the_second_call_can_be_turned_off():
    calls = []
    result = await ask_from_line(context(*SEEN), lambda prompt: calls.append(prompt) or {"answer": "x"}, again=False)
    assert (len(calls), result.reply, result.lines) == (1, {"answer": "x"}, ())


@pytest.mark.parametrize("limit", [9, 16, 24, 30, 45, 60])
@pytest.mark.asyncio
async def test_every_prompt_stays_within_the_limit(limit):
    prompts = []
    size = lambda text: len(text.split())  # noqa: E731
    await ask_from_line(context(*SEEN), lambda prompt: prompts.append(prompt) or {"answer": "x"}, "Reply.",
                        max_tokens=limit, count_tokens=size)
    assert prompts and all(size(prompt) <= limit for prompt in prompts)
