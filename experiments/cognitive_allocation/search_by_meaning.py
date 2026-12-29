"""Does searching memory by meaning find, and get answered, what word search misses?

Both searches are ``MemoryRetriever``, with and without ``embed``, over the same 56 or
55 notes. Seeds below 100 are for development (offices); the others ask about boats.

    uv run --no-sync python -m experiments.cognitive_allocation.search_by_meaning --seeds 1 --out results/<name>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from experiments.cognitive_allocation.effort_signals import ask, prompt_for
from experiments.cognitive_allocation.handbook import BOAT_TOPICS, BOATS, NOT_STATED, OFFICES, TOPICS
from experiments.cognitive_allocation.look_again import KINDS, OTHER_WORDS
from nsa.runtime.embedders import TransformersEmbedder
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation


def build_cases(seed: int, count: int, same_words: bool) -> list[dict]:
    rng = random.Random(seed)
    topics, names = (TOPICS, OFFICES) if seed < 100 else (BOAT_TOPICS, BOATS)
    cases = []
    for index in range(count):
        kind = KINDS[index % len(KINDS)]
        topic, name = rng.choice(list(topics)), rng.choice(names)
        values = {(t, o): v for t, (_, _, low, high) in topics.items()
                  for o, v in zip(names, rng.sample(range(low, high + 1), len(names)))}
        lines = {key: topics[key[0]][0].format(o=key[1], v=v) for key, v in values.items()}
        needed, expected = lines[topic, name], str(values[topic, name])
        if kind == "missing":
            del lines[topic, name]
            needed, expected = None, NOT_STATED
        notes = list(lines.values())
        rng.shuffle(notes)
        question = (topics[topic][1] if same_words else OTHER_WORDS[topic]).format(o=name)
        cases.append({"id": f"{seed}-{index}", "kind": kind, "question": question,
                      "expected": expected, "needed": needed, "notes": notes})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--same-words", action="store_true", help="ask in the notes' own words")
    parser.add_argument("--search-only", action="store_true", help="do not ask the model")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.out and os.path.exists(args.out):
        parser.error("--out exists")
    embed = TransformersEmbedder()
    searches = {"words": MemoryRetriever(max_records=args.k), "meaning": MemoryRetriever(max_records=args.k, embed=embed)}
    rows = [case for seed in args.seeds for case in build_cases(seed, args.count, args.same_words)]
    for case in rows:
        memory = tuple(MemoryRecord(
            str(i), MemoryKind.SEMANTIC, text, "notes", 1.0, MemoryValidation.VERIFIED, float(i),
        ) for i, text in enumerate(case.pop("notes")))
        case["shown"], case["search_seconds"] = {}, {}
        for name, search in searches.items():
            started = time.perf_counter()
            case["shown"][name] = [r.content for r in search.retrieve(memory, (case["question"],), 0.0)]
            case["search_seconds"][name] = time.perf_counter() - started
    del embed, searches
    for case in rows if not args.search_only else ():
        case["answers"] = {name: ask(args.base_url, args.model, prompt_for({"lines": lines, "question": case["question"]}))
                           for name, lines in case["shown"].items()}
    if args.out:
        with open(args.out, "x") as handle:
            json.dump({"config": vars(args), "rows": rows}, handle, indent=1)
    for name in ("words", "meaning"):
        there = [r for r in rows if r["needed"]]
        line = f"{name:8} found {sum(r['needed'] in r['shown'][name] for r in there)} of {len(there)}"
        if not args.search_only:
            for kind in dict.fromkeys(KINDS):
                some = [r for r in rows if r["kind"] == kind]
                line += f", {kind} right {sum(r['answers'][name]['answer'] == r['expected'] for r in some)} of {len(some)}"
        print(line, f"({1000 * sum(r['search_seconds'][name] for r in rows) / len(rows):.0f} ms a search)")


if __name__ == "__main__":
    main()
