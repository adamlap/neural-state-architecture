"""Can the runtime answer from latent state after the text has gone?

Eighteen facts arrive six at a time. The runtime keeps the last six texts. The
question then concerns any one fact. Answers are generated, not multiple choice.

    uv run --no-sync python -m experiments.latent_state.recall --phrasing value_last
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path

from nsa.cognition.latent_state import LatentState
from nsa.runtime.latent_model import LatentTransformersModel
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

NAMES = "Anna Boris Clara David Elena Frank Grace Henry Irene Jack".split()
VALUES = {
    "favourite colour": "red blue green yellow purple orange black white".split(),
    "pet": "cat dog horse rabbit snake fish parrot turtle".split(),
    "home city": "Paris London Rome Berlin Madrid Tokyo Moscow Cairo".split(),
}
PHRASINGS = {
    "value_last": "{name}'s {what} is {value}.",
    "value_first": "{value} is {name}'s {what}.",
    "value_middle": "{name}'s {what} is {value}, according to the survey we did last week.",
}


def build(seed: int, count: int, phrasing: str) -> list[dict]:
    rng, cases = random.Random(seed), []
    for _ in range(count):
        people = rng.sample(NAMES, 6)
        facts = [(n, w, v) for w in VALUES for n, v in zip(people, rng.sample(VALUES[w], 6))]
        rng.shuffle(facts)
        name, what, value = rng.choice(facts)
        cases.append({
            "facts": [PHRASINGS[phrasing].format(name=n, what=w, value=v) for n, w, v in facts],
            "question": f"What is {name}'s {what}?", "value": value,
        })
    return cases


def text_answer(model: LatentTransformersModel, facts: list[str], question: str) -> str:
    """The same model and prompt, with the notes as ordinary text."""
    tok = model._tokenizer
    prompt = tok.apply_chat_template([{"role": "user", "content":
        f"Notes: {' '.join(facts) or 'none.'}\n{question} Answer with one word."}],
        tokenize=False, add_generation_prompt=True)
    batch = tok([prompt], return_tensors="pt").to(model.device)
    out = model._model.generate(**batch, max_new_tokens=model.max_new_tokens, do_sample=False)
    return tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


async def latent_answer(model, case: dict, scramble: random.Random | None = None, **options) -> str:
    runtime = UnifiedCognitiveRuntime(model, max_observations=6, **options)
    for start in range(0, len(case["facts"]), 6):
        await runtime.step(observations=case["facts"][start:start + 6])
    if scramble is not None:
        # Same addresses, each now pointing at another slot's content.
        slots = runtime.state.latent.slots
        shift = scramble.randrange(1, len(slots))
        mixed = tuple(replace(s, contents=slots[(i + shift) % len(slots)].contents) for i, s in enumerate(slots))
        runtime = UnifiedCognitiveRuntime(model, initial_state=CognitiveRuntimeState(
            latent=LatentState(model.encoder, mixed)))
    step = await runtime.step(case["question"])
    return step.proposal.metadata["answer"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phrasing", choices=PHRASINGS, required=True)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model = LatentTransformersModel(max_new_tokens=8)
    retriever, rng = MemoryRetriever(max_records=1), random.Random(args.seed)
    right: dict[str, list[bool]] = {}
    for case in build(args.seed, args.cases, args.phrasing):
        facts, question = case["facts"], case["question"]
        records = [MemoryRecord(f"m{i}", MemoryKind.SEMANTIC, f, "user", 0.9, MemoryValidation.VERIFIED, float(i))
                   for i, f in enumerate(facts)]
        answers = {
            "latent": asyncio.run(latent_answer(model, case)),
            "latent, averages off": asyncio.run(latent_answer(model, case, appraiser=None)),
            "latent, scrambled": asyncio.run(latent_answer(model, case, rng)),
            "last 6 texts": text_answer(model, facts[-6:], question),
            "all 18 texts": text_answer(model, facts, question),
            "retrieved text": text_answer(
                model, [r.content for r in retriever.retrieve(records, [question], 0.0)], question),
            "nothing": text_answer(model, [], question),
        }
        for arm, answer in answers.items():
            right.setdefault(arm, []).append(case["value"].lower() in answer.lower())
    print(args.phrasing, {arm: f"{sum(r)}/{len(r)}" for arm, r in right.items()}, flush=True)
    if args.out:
        args.out.write_text(json.dumps({
            "phrasing": args.phrasing, "seed": args.seed, "encoder": model.encoder, "correct": right,
        }) + "\n")


if __name__ == "__main__":
    main()
