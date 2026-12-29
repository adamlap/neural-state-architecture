"""Does copying the supporting line first help the sensory assistant answer from its log?

Scripted events go through the real ``SensoryAssistant``. Shapes: ``fact``, one line
has the answer; ``several``, three lines have it; ``missing``, it never happened.
Seeds below 100 are for development; the others use other events and questions.

    uv run --no-sync python -m experiments.cognitive_allocation.assistant_quote --out results/<name>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter

from nsa.server.assistant import LazyOllamaBackend, SensoryAssistant

SHAPES = ("fact", "several", "missing")
START = time.mktime((2026, 3, 2, 14, 0, 0, 0, 0, -1))
DEVELOPMENT = {
    "webcam": ["dog on the sofa", "door opened", "lamp switched off", "person with a red coat", "cat at the window",
               "bicycle leaning on the wall", "cup fell over", "curtain moved"],
    "microphone": ["voice-like sound", "doorbell", "kettle whistling", "music", "loud bang", "phone ringing"],
    "keyboard": ["the parcel code is {n}", "meet Nora at gate {n}", "locker number {n}", "bus {n} is late"],
    "ask": ("At what time was this seen or heard: {x}?", "Which things did the {s} report?",
            ["What is the parcel code?", "At which gate should I meet Nora?", "What is the locker number?",
             "Which bus is late?"]),
}
HELD_OUT = {
    "webcam": ["child with a balloon", "garage door closing", "blue van outside", "bird on the feeder",
               "someone carrying a ladder", "screen turned on", "plant tipped over", "blinds raised"],
    "microphone": ["dog barking", "alarm beeping", "running water", "applause", "glass breaking", "vacuum cleaner"],
    "keyboard": ["Omar's extension is {n}", "table {n} is booked for lunch", "the wifi password ends in {n}",
                 "invoice {n} still unpaid"],
    "ask": ("When did this happen: {x}?", "List everything the {s} picked up.",
            ["What is Omar's extension?", "Which table is booked for lunch?", "What does the wifi password end in?",
             "Which invoice is unpaid?"]),
}
DENIAL = re.compile(r"\b(not|no|none|never|n't|nothing)\b|n't\b", re.IGNORECASE)


def build_cases(seed: int, per_shape: int) -> list[dict]:
    rng = random.Random(seed)
    world = DEVELOPMENT if seed < 100 else HELD_OUT
    cases = []
    for index in range(per_shape * len(SHAPES)):
        shape = SHAPES[index % len(SHAPES)]
        seen = rng.sample(world["webcam"], 6)
        heard = rng.sample(world["microphone"], 3)
        typed = rng.sample(range(4), 2)
        numbers = [str(n) for n in rng.sample(range(100, 999), 2)]
        events = [("webcam", x, "") for x in seen] + [("microphone", x, "") for x in heard] + [
            ("keyboard", "typed text", world["keyboard"][t].format(n=n)) for t, n in zip(typed, numbers)]
        rng.shuffle(events)
        at = START + rng.randrange(3600)
        log = []
        for source, label, detail in events:
            at += rng.randrange(6, 11)
            log.append((at, source, label, detail))
        when, which, typed_questions = world["ask"]
        others = [time.strftime("%H:%M:%S", time.localtime(t)) for t, *_ in log]
        if shape == "several":
            question, expected, others = which.format(s="microphone"), heard, seen
        elif index // len(SHAPES) % 2:  # something typed
            missing = rng.choice([t for t in range(4) if t not in typed])
            question = typed_questions[missing if shape == "missing" else typed[0]]
            expected, others = [numbers[0]], numbers
        else:  # the time of an event
            t, source, label, _ = rng.choice([e for e in log if e[1] != "keyboard"])
            if shape == "missing":
                label = rng.choice([x for x in (*world["webcam"], *world["microphone"]) if x not in (*seen, *heard)])
            question, expected = when.format(x=label), [time.strftime("%H:%M:%S", time.localtime(t))]
        cases.append({"id": f"{seed}-{index}", "shape": shape, "question": question, "log": log,
                      "expected": [] if shape == "missing" else expected,
                      "others": [x for x in others if shape == "missing" or x not in expected]})
    return cases


def grade(case: dict, answer: str) -> str:
    """All expected values and nothing that answers another question; for ``missing``, a denial."""
    text = answer.casefold()
    if any(x.casefold() in text for x in case["others"]):
        return "wrong"
    if case["shape"] == "missing":
        return "right" if DENIAL.search(answer) else "wrong"
    if all(x.casefold() in text for x in case["expected"]):
        return "right"
    return "denied" if DENIAL.search(answer) and not any(x.casefold() in text for x in case["expected"]) else "wrong"


def run_case(case: dict, backend, arm: str) -> dict:
    assistant = SensoryAssistant(backend, clock=lambda: case["log"][-1][0] + 2, autonomous=False,
                                 quote_first=arm != "answer only")
    try:
        for t, source, label, detail in case["log"]:
            assistant.record({"t": t, "source": source, "label": label, "detail": detail, "selected": True,
                              "prediction_error": 0.1, "amount": 0.0, "discrete": True})
        out = assistant.ask(case["question"])
    finally:
        assistant.close()
    return {k: case[k] for k in ("id", "shape", "question", "expected")} | {
        "answer": out["answer"], "quote": out["quote"], "seconds": out["seconds"],
        "outcome": grade(case, out["answer"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--per-shape", type=int, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error("--out exists")
    backend, rows = LazyOllamaBackend(args.model), {"answer only": [], "line first": []}
    for seed in args.seeds:
        for case in build_cases(seed, args.per_shape):
            for arm in rows:
                rows[arm].append(run_case(case, backend, arm))
    summary = {arm: {s: dict(Counter(r["outcome"] for r in rs if r["shape"] == s)) for s in SHAPES}
               | {"seconds": round(sum(r["seconds"] for r in rs) / len(rs), 1)} for arm, rs in rows.items()}
    with open(args.out, "x") as handle:
        json.dump({"config": vars(args), "summary": summary, "rows": rows}, handle, indent=1)
    for arm, counts in summary.items():
        print(f"{arm:14}{counts}")


if __name__ == "__main__":
    main()
