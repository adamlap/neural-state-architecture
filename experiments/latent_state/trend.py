"""Can a small running state tell whether things are getting better or worse?

Forty short comments arrive one at a time and their mood drifts, with noise. A
case drifts between bad and mixed or between mixed and good, in either direction,
so the average mood says nothing about the trend and the ending settles only half
of the cases.

    uv run --no-sync python -m experiments.latent_state.trend
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

GOOD = [
    "The parcel turned up a day early.", "Support solved it in five minutes.",
    "I would order from them again.", "The room was spotless.", "It worked straight out of the box.",
    "The staff went out of their way for us.", "Our kids had a wonderful time.",
    "It costs less than I expected.", "The soup was delicious.", "Setting it up took no effort.",
    "They refunded me without any fuss.", "The battery lasts all week.",
]
BAD = [
    "The parcel never turned up.", "I waited an hour on the phone.",
    "I will not order from them again.", "The room smelled of damp.", "It stopped working after a day.",
    "The staff ignored us.", "Our kids were bored within minutes.",
    "They charged me twice.", "The soup was cold.", "Setting it up took all weekend.",
    "Nobody answered my refund request.", "The battery died before lunch.",
]


# (share of good comments at the start, at the end); improving cases come first.
DRIFTS = [(0.1, 0.5), (0.5, 0.9), (0.9, 0.5), (0.5, 0.1)]


def build(seed: int, count: int, length: int) -> list[dict]:
    rng, cases = random.Random(seed), []
    for index in range(count):
        start, end = DRIFTS[index % 4]
        texts = []
        for step in range(length):
            share_good = start + (end - start) * step / (length - 1)
            texts.append(rng.choice(GOOD if rng.random() < share_good else BAD))
        cases.append({"texts": texts, "better": end > start})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cases", type=int, default=400, help="for the running states, which are cheap")
    parser.add_argument("--text-cases", type=int, default=80, help="for prompts holding the comments")
    parser.add_argument("--length", type=int, default=40)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import torch
    from nsa.runtime.latent_model import LatentTransformersModel

    torch.set_grad_enabled(False)
    holder = LatentTransformersModel()
    tok, model = holder._tokenizer, holder._model
    cases = build(args.seed, args.cases, args.length)
    truth = [c["better"] for c in cases]

    def last_logits(prompts: list[str], batch: int = 8) -> torch.Tensor:
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts]
        return torch.cat([
            model(**tok(texts[i:i + batch], return_tensors="pt", padding=True), logits_to_keep=1).logits[:, -1]
            for i in range(0, len(texts), batch)
        ])

    def prefers(logits: torch.Tensor, yes: str, no: str) -> torch.Tensor:
        return logits[:, tok.encode(yes)[0]] - logits[:, tok.encode(no)[0]]

    def score(values) -> str:
        values = [float(v) for v in values]
        right = sum((v > 0) == t for v, t in zip(values, truth))
        return f"{right}/{len(values)} = {100 * right / len(values):.0f}%"

    def ask(notes: list[list[str]]) -> torch.Tensor:
        # Remove the model's standing preference for one of the two words.
        return prefers(last_logits([
            "Customer comments, oldest first:\n" + "\n".join(n)
            + "\nOver time, are the comments getting better or worse? Answer with one word: better or worse."
            for n in notes]), "better", "worse")

    results: dict[str, str] = {}
    vocabulary = GOOD + BAD
    index = {text: i for i, text in enumerate(vocabulary)}

    ids = torch.tensor([[index[t] for t in c["texts"]] for c in cases])
    order = torch.stack([torch.randperm(args.length, generator=torch.Generator().manual_seed(i))
                         for i in range(len(cases))])
    shuffled = ids.gather(1, order)

    def run(table, ids):
        """Two running states per case: everything so far, and a faster-moving average."""
        overall = recent = table[ids[:, 0]]
        for n in range(1, ids.shape[1]):
            new = table[ids[:, n]]
            overall, recent = overall + (new - overall) / (n + 1), recent + 0.1 * (new - recent)
        return overall, recent

    # Latent: two vectors in all, however many comments arrive. The mood direction
    # comes from generic sentences, not from these comments.
    read = len(model.model.layers) // 2

    def encode(texts):
        batch = tok(texts, return_tensors="pt", padding=True)
        hidden = model.model(**batch, output_hidden_states=True).hidden_states[read + 1]
        mask = batch["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1)

    table = encode(vocabulary)
    axis = (encode(["This is great.", "I am very happy.", "What a success."])
            - encode(["This is terrible.", "I am very unhappy.", "What a failure."])).mean(0)
    overall, recent = run(table, ids)
    results["latent change along the mood direction"] = score((recent - overall) @ axis)
    results["  only the fast average"] = score(recent @ axis - (recent @ axis).median())
    mixed_overall, mixed_recent = run(table, shuffled)
    results["  comments in shuffled order"] = score((mixed_recent - mixed_overall) @ axis)
    right = torch.stack([
        (((recent - overall) @ axis[torch.randperm(len(axis), generator=torch.Generator().manual_seed(i))] > 0)
         == torch.tensor(truth)).float().mean() for i in range(200)
    ])
    results["  200 random directions, mean"] = f"{100 * right.mean():.0f}%"
    results["  200 random directions, best sign each"] = f"{100 * torch.maximum(right, 1 - right).mean():.0f}%"

    # The model reads the two states itself, each written where one comment would be.
    holder_prompt = tok.apply_chat_template([{
        "role": "user", "content": "Comment: ? end.\nIs this comment good or bad? Answer with one word: good or bad.",
    }], tokenize=False, add_generation_prompt=True)
    batch = tok([holder_prompt], return_tensors="pt")
    place = int((batch["input_ids"][0] == holder._placeholder).nonzero()[0])

    def read_state(states):
        def write(_module, _inputs, output):
            hidden = (output[0] if isinstance(output, tuple) else output).clone()
            hidden[:, place] = states
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        hook = model.model.layers[read].register_forward_hook(write)
        try:
            many = {k: v.expand(len(states), -1) for k, v in batch.items()}
            return prefers(model(**many, logits_to_keep=1).logits[:, -1], "good", "bad")
        finally:
            hook.remove()

    some = slice(0, args.text_cases)
    results["latent states read by the model"] = score(read_state(recent[some]) - read_state(overall[some]))

    # The strong simple rival: ask the model about each comment, keep two numbers.
    each = prefers(last_logits([f"Comment: {t}\nIs this comment good or bad? Answer with one word: good or bad."
                                for t in vocabulary]), "good", "bad")
    results["mood asked of each comment"] = (
        f"{int((each[:12] > each.median()).sum() + (each[12:] <= each.median()).sum())}/24 comments right")

    for name, seen in (("one mood number per comment, averaged", ids),
                       ("  mood numbers, comments shuffled", shuffled)):
        slow, fast = run(each[:, None], seen)
        results[name] = score((fast - slow)[:, 0])

    texts = [c["texts"] for c in cases[some]]
    for name, notes in (("all 40 texts in the prompt", texts), ("last 6 texts", [t[-6:] for t in texts]),
                        ("first 6 and last 6 texts", [t[:6] + t[-6:] for t in texts])):
        values = ask(notes)
        results[name] = score(values)
        results[f"  {name}, bias removed"] = score(values - values.median())
    for name, value in results.items():
        print(f"{name:45}{value}", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"seed": args.seed, "length": args.length,
                                        "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
