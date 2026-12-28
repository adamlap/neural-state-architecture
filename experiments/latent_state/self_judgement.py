"""Does the runtime's running average of its own judgements answer a trend question?

The cases of ``trend.py``, fed through the runtime ten comments at a time. The
model then answers in its own words, with nothing adjusted afterwards.

    uv run --no-sync python -m experiments.latent_state.self_judgement
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from experiments.latent_state.trend import BAD, GOOD, build
from nsa.runtime.latent_model import LatentTransformersModel
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime

QUESTION = "Over time, are things getting better or worse?"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--cases", type=int, default=80)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model = LatentTransformersModel()
    # The same comments recur across cases, so each is judged by the model once.
    judged = dict(zip(GOOD + BAD, model.judge(GOOD + BAD)))

    async def ask(texts: list[str], averages: bool) -> tuple[str, float | None]:
        runtime = UnifiedCognitiveRuntime(
            model, max_observations=6,
            appraiser=(lambda new: [judged[t] for t in new]) if averages else None)
        for start in range(0, len(texts), 10):
            await runtime.step(observations=texts[start:start + 10])
        step = await runtime.step(QUESTION)
        change = next((t.change for t in runtime.state.trends if t.name == "mood"), None)
        return step.proposal.metadata["answer"], change

    rng, right, answers = random.Random(args.seed), {}, {}
    for case in build(args.seed, args.cases, 40):
        mixed = rng.sample(case["texts"], len(case["texts"]))
        for arm, texts, averages in (("with averages", case["texts"], True),
                                     ("with averages, comments shuffled", mixed, True),
                                     ("without averages", case["texts"], False)):
            answer, change = asyncio.run(ask(texts, averages))
            said = answer.lower()
            better = said.startswith(("better", "improv"))
            worse = said.startswith("wors")
            right.setdefault(arm, []).append(better if case["better"] else worse)
            answers.setdefault(arm, {}).setdefault(said, 0)
            answers[arm][said] += 1
            if arm == "with averages":
                right.setdefault("  sign of the average alone", []).append((change > 0) == case["better"])
    results = {arm: f"{sum(r)}/{len(r)}" for arm, r in right.items()}
    for arm, value in results.items():
        print(f"{arm:36}{value}  {answers.get(arm, '')}", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"seed": args.seed, "results": results, "answers": answers}, indent=2) + "\n")


if __name__ == "__main__":
    main()
