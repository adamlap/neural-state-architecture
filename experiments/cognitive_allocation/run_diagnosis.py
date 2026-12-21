"""Why does everything-on lose to retrieval alone? Targeted variants of ``full``.

In the held-out runs the full arm was right in 87% of answers the deep model
gave after a lookup and 16% of answers the fast model gave. These variants test
that and the seeker. Development seeds only: a fix found here still has to be
confirmed on cases nobody has looked at.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from types import SimpleNamespace

from experiments.cognitive_allocation import run_evaluation as ev
from experiments.research_common.memory_guard import prepare_model
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth, FixedDepthAllocator
from nsa.runtime.seeking import InformationSeeker


def lookups_only(proposal):
    """Fast samples may agree on what to look up, never on an answer."""
    return None if str(proposal.predictions[0].value) else ev.agreement_key(proposal)


def deep_answers() -> dict:
    return {"agreement": lookups_only, "allocator": AdaptiveDepthAllocator(explore_interval=None)}


def always_deep() -> dict:
    return {"allocator": FixedDepthAllocator(Depth.DEEP), "agreement": None}


def eager_seeker() -> dict:
    return {"seeker": InformationSeeker(min_gain=0.0, retry_after=1)}


# name -> (base arm, a fresh set of overrides)
VARIANTS = {
    "retrieval_deep": ("retrieval_deep", dict),
    "full": ("full", dict),
    "fast_never_answers": ("full", deep_answers),
    "fast_never_answers_low_gain": (
        "full", lambda: deep_answers() | {"seeker": InformationSeeker(min_gain=0.0)}),
    "fast_never_answers_short_retry": (
        "full", lambda: deep_answers() | {"seeker": InformationSeeker(retry_after=1)}),
    "fast_never_answers_eager_seeker": ("full", lambda: deep_answers() | eager_seeker()),
    "short_circuit_eager_seeker": (
        "full", lambda: deep_answers() | eager_seeker() | {"short_circuit_agreement": True}),
    "always_deep_with_parts": ("full", always_deep),
    "always_deep_eager_seeker": ("full", lambda: always_deep() | eager_seeker()),
}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.seed >= 100:
        raise SystemExit("seeds from 100 up are held out; diagnose on development seeds")

    from nsa.runtime.embedders import TransformersEmbedder

    runs = []
    if os.path.exists(args.out):
        with open(args.out) as handle:
            runs = json.load(handle)["runs"]
    if any(r["arm"] == args.variant and r["seed"] == args.seed for r in runs):
        return
    config = SimpleNamespace(base_url="http://localhost:11434", fast="qwen2.5:0.5b", deep="qwen2.5:3b",
                             num_ctx=4096, max_steps=5)
    prepare_model(config.base_url, config.deep, config.num_ctx)
    embed = TransformersEmbedder()
    base, overrides = VARIANTS[args.variant]
    # Outcome history carries across cases, but each case gets fresh objects.
    rows, history = [], {}
    for case in ev.build_cases(args.seed, args.per_shape):
        row, history = await ev.run_case(base, case, config, history, embed, None, overrides())
        rows.append(row)
    runs.append({"arm": args.variant, "seed": args.seed, "rows": rows})
    with open(args.out + ".tmp", "w") as handle:
        json.dump({"runs": runs}, handle, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(f"{args.variant} seed {args.seed}: {sum(r['correct'] for r in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
