"""Do lexical, linked, geometric and holographic recall find the needed records?

No language model answers anything here: each case is scored on whether the
records that decide it are among the top k returned.

    uv run --no-sync python -m experiments.cognitive_allocation.recall_comparison
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from experiments.cognitive_allocation.run_evaluation import SHAPES, build_cases
from experiments.holographic_state_field.field import HolographicStateField
from nsa.runtime.retrieval import MemoryRetriever, terms
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation

LINK = re.compile(r"^The (\S+) service depends on the (\S+) service\.$")
PART = re.compile(r"^The (\S+) service depends on (\S+)\.$")


def needed(case: dict) -> frozenset[str]:
    """Records without which the question cannot be settled."""
    direct = {m[1]: m[2] for line in case["records"] if (m := LINK.match(line))}
    target = direct.get(case["service"], case["service"])
    parts = {m[2]: line for line in case["records"] if (m := PART.match(line)) and m[1] == target}
    wanted = [parts[case["expected"]]] if case["expected"] in parts else list(parts.values())
    wanted += [line for line in case["records"] if (m := LINK.match(line)) and m[1] == case["service"]]
    return frozenset(wanted)


def holographic(records: list[str], query: str, *, side: int, seed: int = 7) -> list[str]:
    """Rank records by superposing (words of record -> record) in one fixed field."""
    field = HolographicStateField(
        [str(i) for i in range(len(records))], height=side, width=side, channels=64, seed=seed,
    )

    def cue(text: str) -> np.ndarray:
        return sum(field._key_pattern(word).reshape(-1) for word in sorted(terms(text)))

    # Rare words carry the cue; a word in every record says nothing about which one.
    words = [terms(record) for record in records]
    counts = {w: sum(w in r for r in words) for w in set().union(*words)}

    def weighted(text: str) -> np.ndarray:
        return sum(field._key_pattern(w).reshape(-1) / counts.get(w, 1) for w in sorted(terms(text)))

    for index, record in enumerate(records):
        field.write_pattern(weighted(record), str(index))
    scores = field.retrieve_pattern(weighted(query)).scores
    return [records[int(i)] for i in sorted(scores, key=lambda i: -scores[i])]


def memories(lines: list[str]) -> list[MemoryRecord]:
    return [
        MemoryRecord(f"m{i}", MemoryKind.SEMANTIC, line, "inventory", 0.9, MemoryValidation.VERIFIED, float(i))
        for i, line in enumerate(lines)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embed", action="store_true", help="add the local embedding model (needs torch)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    def ranked(**options):
        retriever = MemoryRetriever(max_records=args.k, **options)
        return lambda lines, query: [r.content for r in retriever.retrieve(memories(lines), [query], 0.0)]

    arms = {
        "lexical": ranked(),
        "linked": ranked(linked=True),
        "holographic_32": lambda lines, query: holographic(lines, query, side=32)[: args.k],
        "holographic_64": lambda lines, query: holographic(lines, query, side=64)[: args.k],
    }
    if args.embed:
        from nsa.runtime.embedders import TransformersEmbedder
        embed = TransformersEmbedder()
        arms["geometric"] = ranked(embed=embed, min_shared_terms=10**6, min_similarity=-1.0)
        arms["lexical+geometric"] = ranked(embed=embed)

    found = {name: dict.fromkeys(SHAPES, 0) for name in arms}
    total = dict.fromkeys(SHAPES, 0)
    for seed in args.seeds:
        for case in build_cases(seed, args.per_shape):
            query = f"The {case['service']} service is failing. Which component it depends on is unhealthy?"
            total[case["shape"]] += 1
            for name, arm in arms.items():
                found[name][case["shape"]] += needed(case) <= set(arm(case["records"], query))

    cases = sum(total.values())
    print(f"{'arm':20}" + "".join(f"{s:>12}" for s in SHAPES) + f"{'all':>12}")
    for name in arms:
        row = [f"{found[name][s]}/{total[s]}" for s in SHAPES] + [f"{sum(found[name].values())}/{cases}"]
        print(f"{name:20}" + "".join(f"{cell:>12}" for cell in row))
    if args.out:
        args.out.write_text(json.dumps(
            {"seeds": args.seeds, "k": args.k, "cases": total, "found": found}, indent=2) + "\n")


if __name__ == "__main__":
    main()
