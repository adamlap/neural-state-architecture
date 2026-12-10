"""Do conditions get better as they collect teacher labels? Synthetic multilingual sentences, the labels as the teacher.

    python experiments/semantic_conditions/study.py [--cache-dir DIR]

Needs numpy and fastembed (downloads the embedding model on first use).
Part 1: accuracy on sentence shapes never seen, after learning from n examples.
Part 2: a stream of all sentences through ``SemanticCondition`` with 8 seed examples; what it does alone, and how well,
split by whether it had already been taught that sentence shape.
"""
from __future__ import annotations

import argparse
import random

from data import CONDITIONS, load

from nsa.cognition.conditions import CachedEmbedder, SemanticCondition
from nsa.cognition.trust import TrustLedger, TrustPolicy

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def learning_curve(embedder, condition, counts=(8, 16, 32, 64, 128, 160), seeds=10):
    train, test = load(condition, "train"), load(condition, "test")
    for n in counts:
        right, sure_right, sure = [], 0, 0
        for seed in range(seeds):
            rng = random.Random(seed)
            sample = []
            for label in (True, False):
                sample += rng.sample([r for r in train if r[1] is label], n // 2)
            c = SemanticCondition(condition, embedder)
            for text, label, _, _ in sample:
                c.add_example(text, label)
            hits = 0
            for text, label, _, _ in test:
                score, margin = c.score(text)
                hits += (score > 0) == label
                if abs(score) >= margin:
                    sure += 1
                    sure_right += (score > 0) == label
            right.append(hits / len(test))
        yield n, sum(right) / seeds, sure / (seeds * len(test)), sure_right / sure if sure else None


def stream(embedder, condition, policy, seed):
    rows = load(condition, "train", seed) + load(condition, "test", seed)
    truth = {text: label for text, label, _, _ in rows}
    random.Random(seed).shuffle(rows)
    c = SemanticCondition(condition, embedder, ledger=TrustLedger(policy), teacher=lambda _, text: truth[text])
    first = [r for label in (True, False) for r in [x for x in rows if x[1] is label][:4]]
    for text, label, _, _ in first:
        c.add_example(text, label)
    known = {frame for *_, frame in first}                      # sentence shapes it has been shown
    tally = {"seen shape": [0, 0], "new shape": [0, 0]}         # [answered alone, wrong]
    total = 0
    for row in rows:
        if row in first:
            continue
        text, label, _, frame = row
        verdict = c.evaluate(text)
        total += 1
        if verdict.source == "learned":
            cell = tally["seen shape" if frame in known else "new shape"]
            cell[0] += 1
            cell[1] += verdict.value != label
        else:
            known.add(frame)
    return tally, total


def main() -> None:
    from fastembed import TextEmbedding

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    model = TextEmbedding(MODEL, cache_dir=parser.parse_args().cache_dir, threads=2)
    embedder = CachedEmbedder(lambda texts: list(model.embed(list(texts))), MODEL)
    for condition in CONDITIONS:
        print(f"\n{condition}\n  examples  accuracy  past the margin  right there")
        for n, accuracy, share, sure in learning_curve(embedder, condition):
            print(f"  {n:8} {accuracy:9.0%} {share:16.0%} {'-' if sure is None else format(sure, '.0%'):>12}")
        for name, policy in (("default policy", TrustPolicy()), ("lenient (30 samples, 0.9)", TrustPolicy(min_samples=30, min_agreement=0.9, min_lower_bound=0.75))):
            runs = [stream(embedder, condition, policy, s) for s in range(5)]
            total = sum(n for _, n in runs)
            for shape in ("seen shape", "new shape"):
                alone, wrong = (sum(t[shape][i] for t, _ in runs) for i in (0, 1))
                print(f"  stream, {name}, {shape:10}: answered alone {alone / total:4.0%} of all, wrong {wrong / alone if alone else 0:.1%} of those")


if __name__ == "__main__":
    main()
