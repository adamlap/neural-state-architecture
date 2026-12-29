"""Is an improbable answer a good moment to look something up again?

Each question gets an answer from the first page of search results and another after
the next page, so any rule for looking again can be replayed on the same answers.
Questions use other words than the notes, so the first page often misses the entry.
``stated`` is in the notes, ``missing`` is not.
Seeds below 100 are for development (offices); the others ask about boats.

    uv run --no-sync python -m experiments.cognitive_allocation.look_again --seeds 1 --out results/<name>.json
    uv run --no-sync python -m experiments.cognitive_allocation.look_again --replay results/<name>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random

from experiments.cognitive_allocation.effort_signals import ask, prompt_for
from experiments.cognitive_allocation.handbook import BOAT_TOPICS, BOATS, NOT_STATED, OFFICES, TOPICS
from nsa.runtime.retrieval import terms

KINDS = ("stated", "stated", "missing")
OTHER_WORDS = {
    "notice": "If somebody quits in {o}, how long before must we be told?",
    "leave": "How much vacation does a person in {o} receive?",
    "meals": "Travelling for work from {o}: what is the most a person can pay for lunch and dinner?",
    "laptop": "How old does a computer in {o} get before a new one arrives?",
    "parking": "How many cars fit outside at {o}?",
    "training": "How much time can a person in {o} put into courses?",
    "remote": "How often can a person in {o} skip the commute?",
    "fuel": "What does the tank of the {o} hold?",
    "speed": "How quick is the {o}?",
    "crew": "How many sailors must be aboard the {o} on open sea?",
    "service": "When is maintenance of the {o} motor due?",
    "rope": "How deep can the {o} moor, going by its ground tackle?",
    "price": "What is the rental rate of the {o}?",
    "berths": "How many guests can stay overnight on the {o}?",
}


def build_cases(seed: int, count: int, page: int) -> list[dict]:
    rng = random.Random(seed)
    topics, names = (TOPICS, OFFICES) if seed < 100 else (BOAT_TOPICS, BOATS)
    cases = []
    for index in range(count):
        kind = KINDS[index % len(KINDS)]
        topic, one = rng.choice(list(topics)), rng.choice(names)
        values = {(t, o): v for t, (_, _, low, high) in topics.items()
                  for o, v in zip(names, rng.sample(range(low, high + 1), len(names)))}
        question, expected = OTHER_WORDS[topic].format(o=one), str(values[topic, one])
        needed = topics[topic][0].format(o=one, v=expected)
        if kind == "missing":
            del values[topic, one]
            expected = NOT_STATED
        lines = [topics[t][0].format(o=o, v=v) for (t, o), v in values.items()]
        rng.shuffle(lines)
        wanted = terms(question)
        lines.sort(key=lambda line: -len(wanted & terms(line)))
        first, second = lines[:page], lines[:2 * page]
        cases.append({"id": f"{seed}-{index}", "kind": kind, "question": question, "expected": expected,
                      "pages": [first, second], "found": [needed in some for some in (first, second)]})
    return cases


def right(row: dict, look: int) -> bool:
    return row["answers"][look]["answer"] == row["expected"]


def outcome(row: dict, again: bool, keep_best: bool) -> bool:
    if again and keep_best and row["answers"][1]["probability"] < row["answers"][0]["probability"]:
        again = False
    return right(row, int(again))


def replay(rows: list[dict], limits) -> None:
    for keep_best in (False, True):
        first = [outcome(r, False, keep_best) for r in rows]
        gain = [outcome(r, True, keep_best) - f for r, f in zip(rows, first)]
        print(f"keep the more probable answer: {keep_best}; {len(rows)} questions: once {sum(first)}, always twice {sum(first) + sum(gain)}")
        rules = {f"probability < {x}": [r["answers"][0]["probability"] < x for r in rows] for x in limits}
        rules['said "not stated"'] = [r["answers"][0]["answer"] == NOT_STATED for r in rows]
        rng = random.Random(0)
        for name, chosen in rules.items():
            count, got = sum(chosen), sum(g for g, c in zip(gain, chosen) if c)
            draws = [sum(rng.sample(gain, count)) for _ in range(10000)]
            p = (sum(d >= got for d in draws) + 1) / 10001
            print(f"  {name:20} again {count / len(rows):4.0%} right {sum(first) + got:4} "
                  f"random {sum(first) + count * sum(gain) / len(rows):6.1f} p={p:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--page", type=int, default=3)
    parser.add_argument("--out")
    parser.add_argument("--replay", nargs="+")
    parser.add_argument("--limits", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    args = parser.parse_args()
    if args.replay:
        replay([row for name in args.replay for row in json.load(open(name))["rows"]], args.limits)
        return
    if not args.out or os.path.exists(args.out):
        parser.error("--out must name a new file")
    rows = [case for seed in args.seeds for case in build_cases(seed, args.count, args.page)]
    for case in rows:
        case["answers"] = [
            ask(args.base_url, args.model, prompt_for({"lines": page, "question": case["question"]}))
            for page in case["pages"]
        ]
    with open(args.out, "x") as handle:
        json.dump({"config": vars(args), "rows": rows}, handle, indent=1)
    replay(rows, args.limits)


if __name__ == "__main__":
    main()
