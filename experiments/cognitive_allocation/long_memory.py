"""What does a long run forget, and what is the least that keeps it?

One stream of 300 events per seed, then questions about it:

* once: something that happened once, in the first half.
* latest: a setting that changed several times; only the last value is right.
* count: how often something happened, always logged in the same words.
* varied: the same, but each time logged with other details.
* never: something that did not happen.

Seeds below 100 are for development (a house); the others are about a harbour.

Set before the held-out run (seeds 101 to 104, ``--copy``, all arms):

* Past events stay on by default if "default" gets more right than "today"
  (McNemar p < 0.05), and at most 5% of the "never" questions fewer.
* "short" is recommended over "default" if it gets at least as many right in total
  and on "never".
* "everything" is the simple rival. Losing to it is reported, not hidden.
* "varied" is expected to fail: nothing here joins events worded differently.

    uv run --no-sync python -m experiments.cognitive_allocation.long_memory --seeds 1 --out results/<name>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time

from experiments.cognitive_allocation.effort_signals import ask
from experiments.cognitive_allocation.handbook import NOT_STATED
from experiments.cognitive_allocation.shared_context import CHECK_FORMAT, ONE_LINE
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.past_events import remember
from nsa.runtime.prompt_context import render_context
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

KINDS = ("once", "latest", "count", "varied", "never")
WORLDS = {
    "house": {
        "people": ["Anna", "Ben", "Clara", "David", "Emil", "Freya", "Gus", "Hanna"],
        "places": ["kitchen", "garage", "attic", "hallway", "study", "cellar"],
        "things": ["umbrella", "ladder", "guitar", "suitcase", "helmet", "blanket", "camera", "bicycle"],
        "devices": ["boiler", "freezer", "dehumidifier", "fan", "oven", "heater"],
        "set": "The {d} was set to {v}.", "ask_set": "What is the {d} set to now?",
        "fault": "The {d} tripped its fuse.", "ask_fault": "How many times did the {d} trip its fuse?",
        "left": "{p} left a {t} in the {r}.", "ask_left": "What did {p} leave in the {r}?",
        "more": ["at breakfast", "during the storm", "while {p} was out", "after midnight", "just before lunch", "as {p} came home", "again"],
        "filler": ["{p} walked through the {r}.", "The light in the {r} was switched on.", "{p} opened a window in the {r}."],
    },
    "harbour": {
        "people": ["Ivar", "Johan", "Karin", "Lena", "Mats", "Nora", "Olof", "Petra"],
        "places": ["east pier", "boatyard", "fuel dock", "chandlery", "slipway", "ferry terminal"],
        "things": ["net", "anchor", "lantern", "compass", "rope", "barrel", "lifebuoy", "crate"],
        "devices": ["crane", "winch", "bilge pump", "beacon", "conveyor", "compressor"],
        "set": "Somebody turned the {d} to level {v}.", "ask_set": "Which level is the {d} on at the moment?",
        "fault": "The {d} jammed.", "ask_fault": "How often did the {d} jam?",
        "left": "{p} forgot a {t} at the {r}.", "ask_left": "What did {p} forget at the {r}?",
        "more": ["at low tide", "in thick fog", "while {p} was working", "around noon", "before the ferry came", "as {p} took over", "once more"],
        "filler": ["{p} was seen at the {r}.", "A gull landed near the {r}.", "{p} swept the {r}."],
    },
}
REPLY = (f'Answer with one number or one word, or "{NOT_STATED}" if nothing above says. '
         "Also give your confidence that the answer is right, from 0 to 100.\n"
         'Reply with JSON only: {"answer": "<number or word>", "confidence": <0 to 100>}')


def build_stream(seed: int, length: int, questions: int) -> tuple[list[str], list[dict]]:
    rng = random.Random(seed)
    world = WORLDS["house" if seed < 100 else "harbour"]
    events = [rng.choice(world["filler"]).format(p=rng.choice(world["people"]), r=rng.choice(world["places"]))
              for _ in range(length)]
    free = rng.sample(range(length), length)
    cases = []

    def put(text: str, before: int = length) -> int:
        place = next(i for i in free if i < before)
        free.remove(place)
        events[place] = text
        return place

    pairs = rng.sample([(p, r) for p in world["people"] for r in world["places"]], 2 * questions)
    for (person, place) in pairs[:questions]:
        thing = rng.choice(world["things"])
        put(world["left"].format(p=person, t=thing, r=place), length // 2)
        cases.append({"kind": "once", "question": world["ask_left"].format(p=person, r=place), "expected": thing})
    for (person, place) in pairs[questions:]:
        cases.append({"kind": "never", "question": world["ask_left"].format(p=person, r=place), "expected": NOT_STATED})
    for device in world["devices"]:
        values = rng.sample(range(10, 99), rng.randint(3, 5))
        places = sorted(put("", length) for _ in values)
        for at, value in zip(places, values):
            events[at] = world["set"].format(d=device, v=value)
        cases.append({"kind": "latest", "question": world["ask_set"].format(d=device), "expected": str(values[-1])})
        times = rng.randint(1, 7)
        varied = len(cases) % 4 == 3  # every other device
        for more in rng.sample(world["more"], times):
            text = world["fault"].format(d=device)
            put(f"{text[:-1]} {more.format(p=rng.choice(world['people']))}." if varied else text)
        cases.append({"kind": "varied" if varied else "count", "question": world["ask_fault"].format(d=device), "expected": str(times)})
    for index, case in enumerate(cases):
        case["id"] = f"{seed}-{index}"
    return events, cases


def window(recent: int, keep: bool):
    """The state after the whole stream, with the older events kept or lost."""
    def build(events):
        return CognitiveRuntimeState(
            observations=tuple(events[-recent:]), past_events=remember((), events[:-recent], 2048) if keep else (),
        ), {"max_observations": recent}
    return build


ARMS = {
    "today": window(128, False),  # before past events were kept
    "default": window(128, True),
    "short": window(20, True),
    "everything": window(100_000, False),
}


class Model:
    def __init__(self, args) -> None:
        self.args, self.reply, self.prompt = args, {}, ""

    async def propose(self, context):
        self.prompt = render_context(context, ONE_LINE if self.args.copy else REPLY)
        self.reply = {"answer": "", "text": ""} if self.args.search_only else await asyncio.to_thread(
            ask, self.args.base_url, self.args.model, self.prompt, num_ctx=self.args.num_ctx,
            **({"reply_format": CHECK_FORMAT, "num_predict": 250} if self.args.copy else {}))
        return CognitiveProposal()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--questions", type=int, default=5, help="of each kind")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--copy", action="store_true", help="have the model copy the line it answers from")
    parser.add_argument("--search-only", action="store_true", help="do not ask the model")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error("--out exists")
    rows = []
    for arm in args.arms:  # arm by arm, so the server can reuse a long prompt's start
        for seed in args.seeds:
            events, cases = build_stream(seed, args.length, args.questions)
            for case in cases:
                state, options = ARMS[arm](events)
                model = Model(args)
                runtime = UnifiedCognitiveRuntime(model, initial_state=state, clock=lambda: 1e6, **options)
                started = time.perf_counter()
                await runtime.step(case["question"])
                answer = model.reply["answer"]
                rows.append({**case, "arm": arm, "answer": answer, "text": model.reply["text"], "prompt": model.prompt,
                             "right": bool(re.search(rf"\b{re.escape(case['expected'])}\b", answer)),
                             "seconds": time.perf_counter() - started})
            with open(args.out, "w") as handle:  # keep what is done if this is stopped
                json.dump({"config": vars(args), "rows": rows}, handle, indent=1)
    for arm in args.arms:
        some = [r for r in rows if r["arm"] == arm]
        right = {k: f"{sum(r['right'] for r in some if r['kind'] == k)}/{sum(r['kind'] == k for r in some)}" for k in KINDS}
        print(f"{arm:12}{right} words {sum(len(r['prompt'].split()) for r in some) / len(some):.0f}"
              f" seconds {sum(r['seconds'] for r in some) / len(some):.1f}")


if __name__ == "__main__":
    asyncio.run(main())
