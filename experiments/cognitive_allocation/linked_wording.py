"""Does following links between memories work outside the wording it was built on?

Four small worlds in other words than the service map of ``run_evaluation``. A
question needs one record, or a second one that only the first points to. Scored on
whether the needed records are shown; no model answers anything.

    uv run --no-sync python -m experiments.cognitive_allocation.linked_wording
"""
from __future__ import annotations

import argparse
import random

from experiments.cognitive_allocation.recall_comparison import memories
from nsa.runtime.retrieval import MemoryRetriever

PEOPLE = "Anna Boris Clara Dmitri Elena Farid Greta Hugo Ines Jonas Kira Liam Mona Nils Olga Pavel".split()
PLACES = "Lisbon Oslo Turin Ghent Porto Riga Cork Basel Malmo Split Bergen Nantes Leeds Bruges Graz Tartu".split()
THINGS = "lantern compass violin kettle ledger telescope anvil tapestry sextant harp globe chisel abacus loom bellows quill".split()
FOODS = "saffron barley olives honey walnuts figs cheese paprika lentils cider almonds rye plums mustard thyme quinces".split()

# (first fact, second fact, one-step question, two-step question); a, b, c are linked in a chain.
WORLDS = {
    "offices": (PEOPLE, PLACES, FOODS, "{a} works in the {b} office.", "Lunch in {b} is mostly {c}.",
                "Which office does {a} work in?", "What does {a} usually get for lunch?"),
    "museum": (THINGS, PEOPLE, PLACES, "The {a} was donated by {b}.", "{b} grew up near {c}.",
               "Who gave the museum the {a}?", "Where was the donor of the {a} raised?"),
    "notes": (PEOPLE, THINGS, PLACES, "{a} borrowed my {b} last week", "I bought the {b} at a market in {c}",
              "What did {a} take?", "Where is the item {a} has from?"),
    "kitchen": (FOODS, PEOPLE, THINGS, "Only {b} knows how to prepare the {a}.", "{b} keeps recipes under the {c}.",
                "Who can cook with {a}?", "Where would I find the recipe for {a}?"),
}


def build(seed: int, world: str, size: int):
    rng = random.Random(f"{seed}-{world}")
    first, second, third, one, two, ask_one, ask_two = WORLDS[world]
    chains = list(zip(*(rng.sample(names, size) for names in (first, second, third))))
    lines = [text.format(a=a, b=b, c=c) for a, b, c in chains for text in (one, two)]
    rng.shuffle(lines)
    a, b, c = chains[0]
    return lines, [(ask_one.format(a=a), {one.format(a=a, b=b, c=c)}),
                   (ask_two.format(a=a), {one.format(a=a, b=b, c=c), two.format(a=a, b=b, c=c)})]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--size", type=int, default=16)
    args = parser.parse_args()
    arms = {"word match": MemoryRetriever(), "default": MemoryRetriever(fallback=True),
            "linked": MemoryRetriever(linked=True, fallback=True)}
    print(f"{'':12}{'':12}{'one step':>12}{'two steps':>12}{'shown':>8}")
    for world in WORLDS:
        for name, retriever in arms.items():
            found, shown = [0, 0], 0
            for seed in range(args.seeds):
                lines, questions = build(seed, world, args.size)
                for i, (question, needed) in enumerate(questions):
                    got = {r.content for r in retriever.retrieve(memories(lines), [question], 0.0)}
                    found[i] += needed <= got
                    shown += len(got)
            print(f"{world:12}{name:12}" + "".join(f"{f'{n}/{args.seeds}':>12}" for n in found)
                  + f"{shown / args.seeds / 2:8.1f}")


if __name__ == "__main__":
    main()
