"""Replay routing rules on recorded answers and compare each with random choice.

    uv run --no-sync python -m experiments.cognitive_allocation.effort_replay results/<name>.json
"""
from __future__ import annotations

import argparse
import json
import random


def right(row: dict, model: str) -> bool:
    return row[model]["answer"] == row["expected"]


def by_probability(rows, limit):
    """Think again when the fast answer was improbable."""
    return [row["fast"]["probability"] < limit for row in rows]


def by_stated(rows, limit):
    return [(row["fast"]["stated"] or 0.0) < limit for row in rows]


def by_disagreement(rows, _=None):
    return [row["fast"]["answer"] != row["again"]["answer"] for row in rows]


def _average(rows, value, weight=0.3, start=0.5):
    """The recent average of ``value`` before each question."""
    average, seen = start, []
    for row in rows:
        seen.append(average)
        average += weight * (value(row) - average)
    return seen


def by_recent_confidence(rows, limit):
    """Think hard while recent answers were improbable, without looking at this one."""
    return [a < limit for a in _average(rows, lambda r: r["fast"]["probability"])]


def by_surprise(rows, limit):
    """Think hard while recent fast answers turned out wrong. Assumes each outcome becomes known."""
    return [a > limit for a in _average(rows, lambda r: not right(r, "fast"))]


def by_both(rows, limit):
    """Ask more of this answer's probability when recent fast answers were wrong."""
    errors = _average(rows, lambda r: not right(r, "fast"))
    return [row["fast"]["probability"] * (1.0 - error) < limit for row, error in zip(rows, errors)]


RULES = {"probability": by_probability, "stated": by_stated, "disagreement": by_disagreement,
         "recent confidence": by_recent_confidence, "surprise": by_surprise, "both": by_both}


def score(rows, deep) -> int:
    return sum(right(row, "deep" if chosen else "fast") for row, chosen in zip(rows, deep))


def against_random(rows, deep, draws=20000) -> tuple[float, float]:
    """Mean score of random choice with as many deep answers, and how often it does as well."""
    count, target, rng = sum(deep), score(rows, deep), random.Random(0)
    gain = [right(row, "deep") - right(row, "fast") for row in rows]
    fast = sum(right(row, "fast") for row in rows)
    hits = sum(fast + sum(rng.sample(gain, count)) >= target for _ in range(draws))
    return fast + count * sum(gain) / len(rows), (hits + 1) / (draws + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--limits", type=json.loads, default={}, help='JSON, e.g. {"probability": [0.4]}')
    parser.add_argument("--shuffle", type=int, help="replay in a random order with this seed")
    args = parser.parse_args()
    rows = [row for name in args.files for row in json.load(open(name))["rows"]]
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(rows)
    print(f"{len(rows)} questions: fast {score(rows, [0] * len(rows))}, deep {score(rows, [1] * len(rows))}, "
          f"best possible {sum(right(r, 'fast') or right(r, 'deep') for r in rows)}")
    for name, rule in RULES.items():
        for limit in args.limits.get(name, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]):
            deep = rule(rows, limit)
            expected, p = against_random(rows, deep)
            print(f"{name:18}{limit:5} deep {sum(deep) / len(rows):4.0%} right {score(rows, deep):4} "
                  f"random {expected:6.1f} p={p:.4f}")
            if name == "disagreement":
                break


if __name__ == "__main__":
    main()
