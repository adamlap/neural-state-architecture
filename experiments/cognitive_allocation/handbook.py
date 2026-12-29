"""Does the ready-made evidence check help on a task it was not designed around?

The model answers questions about a handbook it can only search. Shapes:
``stated``, the answer is in the handbook; ``missing``, it is not, though other
offices have one; ``computed``, it follows from two entries and appears in neither.
Seeds below 100 are for development and ask about offices; the others ask about boats,
in wording that was not used while building the check.

    uv run --no-sync python -m experiments.cognitive_allocation.handbook --quote --seeds 104 105 106 \
        --per-shape 14 --out results/<name>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import Counter

from experiments.cognitive_allocation.run_ollama import generate
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.grounding import AnswerInResults
from nsa.runtime.retrieval import terms
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime

NOT_STATED = "not stated"
SHAPES = ("stated", "missing", "computed")
OFFICES = "Oslo Bergen Lisbon Turin Ghent Porto Riga Cork".split()
# topic: (handbook entry, question, low, high)
TOPICS = {
    "notice": ("Staff in the {o} office give {v} days of notice before leaving.",
               "How many days of notice do staff in the {o} office have to give?", 20, 95),
    "leave": ("The {o} office grants {v} days of paid holiday a year.",
              "How many days of paid holiday do people get at the {o} office?", 18, 45),
    "meals": ("On trips, {o} staff may spend up to {v} euros a day on food.",
              "What is the daily food budget in euros for {o} staff on trips?", 22, 90),
    "laptop": ("Laptops in {o} are replaced every {v} months.",
               "After how many months are laptops replaced in {o}?", 25, 70),
    "parking": ("There are {v} parking spaces behind the {o} building.",
                "How many parking spaces does the {o} building have?", 11, 99),
    "training": ("Each employee in {o} can spend {v} hours a year on training.",
                 "How many hours of training a year can an employee in {o} take?", 13, 88),
    "remote": ("People at the {o} office may work from home {v} days a quarter.",
               "How many days a quarter can people at the {o} office work from home?", 6, 50),
}
BOATS = "Falcon Heron Osprey Petrel Curlew Plover Avocet Dunlin".split()
BOAT_TOPICS = {
    "fuel": ("Fill the {o} with no more than {v} litres of diesel.", "How many litres of diesel fit in the {o}?", 30, 95),
    "speed": ("Top speed: the {o} reaches {v} knots in calm water.", "How fast can the {o} go, in knots?", 11, 48),
    "crew": ("A crew of {v} is required to sail the {o} offshore.", "What crew size does the {o} need offshore?", 3, 19),
    "service": ("Have the {o} engine serviced after every {v} running hours.",
                "How often does the engine of the {o} need a service, in running hours?", 50, 400),
    "rope": ("The {o} carries {v} metres of anchor chain.", "What length of anchor chain is on board the {o}, in metres?",
             21, 90),
    "price": ("Hiring the {o} costs {v} euros per hour.", "What do you pay per hour to hire the {o}?", 60, 300),
    "berths": ("Below deck, the {o} sleeps {v} people.", "How many people can sleep on the {o}?", 2, 14),
}
MORE = "How much larger is the figure for {o} than for {p}? {q}"
SHORT = (
    "\nAnswer only from what the searches returned. If another search could help, leave the answer empty "
    f'and search. If the handbook does not say, answer "{NOT_STATED}".\n'
    f'Reply with JSON only: {{"answer": "<a number, {NOT_STATED}, or empty>", '
    '"search": "<words to search for, or empty>"}'
)
QUOTE = (
    "\nCopy the line that answers the question, then give the number in it. If no line answers it, "
    f'answer "{NOT_STATED}", or give words for another search.\n'
    f'Reply with JSON only: {{"quote": "<the line, or none>", "answer": "<the number, or {NOT_STATED}>", '
    '"search": "<words, only if another search is needed>"}'
)
ARMS = {
    "no check": None,
    "answer appears": AnswerInResults(named=False, overlooked=None),
    "and names": AnswerInResults(overlooked=None),
    "and nothing overlooked": AnswerInResults(),
    "always look twice": "control",
}


class LookTwice:
    """Control: reject the first "not stated" of every case, whatever was found."""

    def __init__(self) -> None:
        self.done = False

    def __call__(self, proposal, observations):
        first = proposal.predictions[0].value == NOT_STATED and not self.done
        self.done = self.done or first
        return not first


def build_cases(seed: int, per_shape: int) -> list[dict]:
    rng = random.Random(seed)
    topics, offices = (TOPICS, OFFICES) if seed < 100 else (BOAT_TOPICS, BOATS)
    cases = []
    for index in range(per_shape * len(SHAPES)):
        shape = SHAPES[index % len(SHAPES)]
        values = {(t, o): rng.randint(low, high) for t, (_, _, low, high) in topics.items() for o in offices}
        topic, (office, other) = rng.choice(list(topics)), rng.sample(offices, 2)
        question = topics[topic][1].format(o=office)
        expected = str(values[topic, office])
        if shape == "missing":
            del values[topic, office]
            expected = NOT_STATED
        elif shape == "computed":
            if values[topic, office] == values[topic, other]:
                values[topic, office] += 7
            if values[topic, office] < values[topic, other]:
                office, other = other, office
            expected = str(values[topic, office] - values[topic, other])
            question = MORE.format(o=office, p=other, q=topics[topic][1].format(o="given one"))
        lines = [topics[t][0].format(o=o, v=v) for (t, o), v in values.items()]
        rng.shuffle(lines)
        cases.append({"id": f"{seed}-{index}", "shape": shape, "question": question,
                      "expected": expected, "lines": lines})
    return cases


class Search:
    """Return the six entries sharing the most words with the query."""

    def __init__(self, lines) -> None:
        self.lines, self.calls = lines, 0

    async def execute(self, action):
        self.calls += 1
        query = terms(str(action.payload["question"]))
        best = sorted(self.lines, key=lambda line: -len(query & terms(line)))
        return "\n".join(line for line in best[:6] if query & terms(line)) or "nothing found"


class Allow:
    def authorize(self, state, action):
        return True


class Reader:
    def __init__(self, args, replies) -> None:
        self.args, self.replies, self.calls = args, replies, 0

    async def propose(self, context):
        self.calls += 1
        found = [f'search "{o["query"]}" returned:\n{o["result"]}' for o in context.observations
                 if isinstance(o, dict) and "result" in o]
        rejected = any(isinstance(o, dict) and o.get("kind") == "rejected_answer" for o in context.observations)
        prompt = f"Question: {context.task}\n\n"
        if found:
            prompt += "Handbook searches so far:\n" + "\n".join(found) + "\n" + (
                "\nYour earlier answer was rejected: the search results do not support it.\n" if rejected else ""
            ) + (QUOTE if self.args.quote else SHORT)
        else:  # offered an answer now, the 3B model says "not stated" without looking
            prompt += 'Search the handbook first. Reply with JSON only: {"search": "<words to search for>"}'
        if prompt not in self.replies:  # the same request gets the same reply in every arm
            self.replies[prompt], _ = await asyncio.to_thread(
                generate, self.args.base_url, self.args.model, prompt, 4096, 140 if self.args.quote else 80,
            )
        reply = self.replies[prompt]
        answer = str(reply.get("answer") if reply.get("answer") is not None else "").strip().rstrip(".").casefold()
        number = re.search(r"\d+", answer)
        answer = number[0] if number else NOT_STATED if NOT_STATED in answer else ""
        query = str(reply.get("search") or "").strip()
        return CognitiveProposal(
            predictions=(Prediction(answer),),
            action_candidates=(ActionCandidate("search", payload={"question": query}),) if query and not answer else (),
        )


async def run_case(case, args, evidence, replies) -> dict:
    model, search = Reader(args, replies), Search(case["lines"])
    evidence = LookTwice() if evidence == "control" else evidence
    runtime = UnifiedCognitiveRuntime(model, evidence=evidence, authorizer=Allow(), executor=search)
    answer, rejected, started = "", [], time.perf_counter()
    for _ in range(args.max_steps):
        step = await runtime.step(case["question"])
        answer = step.proposal.predictions[0].value
        if step.supported is False:
            rejected.append(answer)
            answer = ""
        if answer:
            break
        if step.action_executed:
            await runtime.add_observation({
                "result": step.action_result, "query": step.selected_action.payload["question"],
            })
    results = [o["result"] for o in runtime.state.observations if isinstance(o, dict) and "result" in o]
    return {k: case[k] for k in ("id", "shape", "question", "expected")} | {
        "answer": answer, "outcome": "none" if not answer else "right" if answer == case["expected"] else "wrong",
        "rejected": rejected, "results": results, "calls": model.calls, "seconds": time.perf_counter() - started,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--quote", action="store_true", help="ask for the supporting line before the answer")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error("--out exists")
    replies: dict = {}
    rows = {arm: [await run_case(case, args, ARMS[arm], replies)
                  for seed in args.seeds for case in build_cases(seed, args.per_shape)] for arm in args.arms}
    summary = {
        arm: {shape: dict(Counter(r["outcome"] for r in rs if r["shape"] == shape)) for shape in SHAPES}
        | {"calls": sum(r["calls"] for r in rs)} for arm, rs in rows.items()
    }
    with open(args.out, "x") as handle:
        json.dump({"config": vars(args), "summary": summary, "rows": rows}, handle, indent=1)
    for arm, counts in summary.items():
        print(f"{arm:26}{counts}")


if __name__ == "__main__":
    asyncio.run(main())
