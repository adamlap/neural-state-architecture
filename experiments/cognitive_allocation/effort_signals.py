"""Can confidence or surprise tell when a fast answer needs the deeper model?

Both models answer every question once, and every signal is recorded, so any routing
rule can be replayed on the same answers. Questions come in blocks of one kind, so
that running averages have something to follow; the shuffled order is their control.
Seeds below 100 are for development (offices); the others ask about boats.

    uv run --no-sync python -m experiments.cognitive_allocation.effort_signals --seeds 1 --out results/<name>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.request

from experiments.cognitive_allocation.handbook import BOAT_TOPICS, BOATS, NOT_STATED, OFFICES, TOPICS
from nsa.runtime.allocation import answer_probability

KINDS = ("stated", "missing", "larger", "highest")
LARGER = "Which has the larger figure, {o} or {p}? {q}"
HIGHEST = "Which one has the highest figure of all? {q}"


def build_stream(seed: int, blocks: int, block: int) -> list[dict]:
    rng = random.Random(seed)
    topics, names = (TOPICS, OFFICES) if seed < 100 else (BOAT_TOPICS, BOATS)
    order = [KINDS[i % len(KINDS)] for i in range(blocks)]
    rng.shuffle(order)
    stream = []
    for number, kind in enumerate(order):
        for _ in range(block):
            topic, (one, two) = rng.choice(list(topics)), rng.sample(names, 2)
            entry, ask, low, high = topics[topic]
            values = dict(zip(names, rng.sample(range(low, high + 1), len(names))))
            question, expected = ask.format(o=one), str(values[one])
            if kind == "missing":
                del values[one]
                expected = NOT_STATED
            elif kind != "stated":
                larger, smaller = (one, two) if values[one] > values[two] else (two, one)
                if kind == "larger":
                    question = LARGER.format(o=one, p=two, q=ask.format(o="given one"))
                    expected = larger
                else:
                    question = HIGHEST.format(q=ask.format(o="given one"))
                    expected = max(values, key=values.get)
            lines = [entry.format(o=o, v=v) for o, v in values.items()]
            rng.shuffle(lines)
            stream.append({"id": f"{seed}-{len(stream)}", "block": number, "kind": kind,
                           "question": question, "expected": expected.casefold(), "lines": lines})
    return stream


def prompt_for(case: dict) -> str:
    return (
        "Notes:\n" + "\n".join(case["lines"]) + f"\n\nQuestion: {case['question']}\n"
        f'Answer from the notes with one number or one name, or "{NOT_STATED}" if they do not say. '
        "Also give your confidence that the answer is right, from 0 to 100.\n"
        'Reply with JSON only: {"answer": "<number or name>", "confidence": <0 to 100>}'
    )


REPLY = {
    "type": "object", "required": ["answer", "confidence"],
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "integer"}},
}


def read_answer(said: str) -> str:
    """"57 days" is 57 and "the Cork building" is cork."""
    said = said.casefold()
    names = [name.casefold() for name in OFFICES + BOATS if name.casefold() in said]
    number = re.search(r"\d+", said)
    if NOT_STATED in said:
        return NOT_STATED
    return names[0] if len(names) == 1 else number[0] if number else said


def ask(base_url: str, model: str, prompt: str, *, temperature: float = 0.0, seed: int = 0,
        reply_format: dict = REPLY, num_predict: int = 40, num_ctx: int = 1024) -> dict:
    body = {
        "model": model, "stream": False, "logprobs": True, "format": reply_format, "keep_alive": "10m",
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    request = urllib.request.Request(
        base_url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    text = reply["message"]["content"]
    found = re.search(r'"answer"\s*:\s*"([^"]*)"', text)
    tokens = [(token["token"], token["logprob"]) for token in reply["logprobs"]]
    stated = re.search(r'"confidence"\s*:\s*(\d+)', text)
    return {"text": text, "answer": read_answer(found[1] if found else ""), "probability": answer_probability(tokens, *found.span(1)) if found else 0.0,
            "stated": min(100, int(stated[1])) / 100 if stated else None, "seconds": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--fast", default="qwen2.5:0.5b")
    parser.add_argument("--deep", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error("--out exists")
    rows = [case for seed in args.seeds for case in build_stream(seed, args.blocks, args.block)]
    for case in rows:
        prompt = prompt_for(case)
        case["fast"] = ask(args.base_url, args.fast, prompt)
        case["again"] = ask(args.base_url, args.fast, prompt, temperature=0.8, seed=1)
    for case in rows:  # one model at a time
        case["deep"] = ask(args.base_url, args.deep, prompt_for(case))
    with open(args.out, "x") as handle:
        json.dump({"config": vars(args), "rows": rows}, handle, indent=1)
    for kind in KINDS:
        some = [r for r in rows if r["kind"] == kind]
        print(kind, len(some), *(f"{m} {sum(r[m]['answer'] == r['expected'] for r in some)}" for m in ("fast", "deep")))


if __name__ == "__main__":
    main()
