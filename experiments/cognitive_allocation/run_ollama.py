"""Compare fixed and adaptive allocation, with and without an agreement check, on Ollama.

Each task has a checkable answer, so a prediction error is 0 (right) or 1 (wrong).
A second probe checks whether a real model fills the information-need fields well
enough for InformationSeeker to act. Small samples: a smoke test, not a result to
generalise from.

    python -m experiments.cognitive_allocation.run_ollama --out results/x.json

Start the server with OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import urllib.request

from experiments.research_common.memory_guard import prepare_model
from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth, FixedDepthAllocator
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.state_contracts import PredictionOutcome
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


def generate(
    base_url: str, model: str, prompt: str, num_ctx: int, num_predict: int = 200,
    temperature: float = 0.0, seed: int = 7,
) -> tuple[dict, dict]:
    """One JSON-mode completion; returns (parsed object, server timing)."""
    body = {
        "model": model, "prompt": prompt, "stream": False, "format": "json",
        "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    request = urllib.request.Request(
        f"{base_url}/api/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        data = json.loads(response.read())
    try:
        parsed = json.loads(data.get("response", ""))
    except ValueError:
        parsed = {}
    timing = {key: data.get(key, 0) / 1e9 for key in ("total_duration", "load_duration")}
    return parsed if isinstance(parsed, dict) else {}, timing


def unit(value) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def build_tasks(count: int, seed: int) -> list[tuple[str, str, str]]:
    """Alternate easy and hard generated tasks: (kind, question, answer)."""
    rng = random.Random(seed)
    words = ["strawberry", "mississippi", "banana", "committee", "parallel", "assessment"]
    tasks = []
    for index in range(count):
        if index % 2 == 0:
            a, b = rng.randint(2, 20), rng.randint(2, 20)
            tasks.append(("easy", f"What is {a} + {b}?", str(a + b)))
            continue
        kind = (index // 2) % 3
        if kind == 0:
            a, b, c = rng.randint(13, 49), rng.randint(13, 49), rng.randint(100, 400)
            tasks.append(("hard", f"What is {a} * {b} - {c}?", str(a * b - c)))
        elif kind == 1:
            word = rng.choice(words)
            letter = rng.choice(sorted(set(word)))
            tasks.append(("hard", f"How many times does the letter '{letter}' appear in '{word}'?",
                          str(word.count(letter))))
        else:
            start, gain, loss = rng.randint(30, 60), rng.randint(5, 25), rng.randint(5, 25)
            tasks.append((
                "hard",
                f"A shop has {start} apples, sells {loss}, then receives twice as many as it sold. "
                f"After that it sells {gain}. How many apples remain?",
                str(start - loss + 2 * loss - gain),
            ))
    rng.shuffle(tasks)
    return tasks


def answer_key(proposal) -> str | float | None:
    """What a proposal answered, normalised so equal answers compare equal."""
    text = str(proposal.predictions[0].value).strip().rstrip(".").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return text.casefold() or None


def correct(answer, expected: str) -> bool:
    text = str(answer).strip().rstrip(".").replace(",", "")
    try:
        return float(text) == float(expected)
    except ValueError:
        return text.casefold() == expected.casefold()


class AnswerModel:
    def __init__(self, base_url: str, model: str, num_ctx: int, *, reason: bool = False) -> None:
        self.base_url, self.model, self.num_ctx = base_url, model, num_ctx
        self.reason = reason
        self.timings: list[dict] = []

    async def propose(self, context):
        # JSON keys are generated in order, so reasoning comes before the answer.
        working = '"reasoning": "<work it out step by step>", ' if self.reason else ""
        prompt = (
            f"Question: {context.task}\n"
            f'Reply with JSON only: {{{working}"answer": "<just the answer>", "confidence": <0 to 1, '
            "how likely your answer is correct>}"
        )
        # The second agreement sample is randomised; everything else is greedy.
        temperature, seed = (0.8, 8) if context.metadata.get("sample") == 1 else (0.0, 7)
        parsed, timing = await asyncio.to_thread(
            generate, self.base_url, self.model, prompt, self.num_ctx,
            500 if self.reason else 200, temperature, seed,
        )
        self.timings.append(timing)
        answer = str(parsed.get("answer", ""))
        confidence = unit(parsed.get("confidence"))
        return CognitiveProposal(
            predictions=(Prediction(answer, confidence=confidence,
                                    metadata={"prediction_id": f"p{context.state.revision}"}),),
            confidence=confidence,
        )


async def run_arm(name, allocator, tasks, fast, deep, agreement=None) -> dict:
    runtime = UnifiedCognitiveRuntime(fast, deep_model=deep, allocator=allocator, agreement=agreement)
    rows = []
    started = time.perf_counter()
    for kind, question, expected in tasks:
        seen = len(fast.timings), len(deep.timings)
        step = await runtime.step(question)
        prediction = step.proposal.predictions[0]
        ok = correct(prediction.value, expected)
        timings = fast.timings[seen[0]:] + deep.timings[seen[1]:]
        await runtime.record_prediction_outcome(PredictionOutcome(
            prediction.metadata["prediction_id"], time.time(), (float(ok),), float(not ok),
        ))
        rows.append({
            "kind": kind, "question": question, "expected": expected, "answer": str(prediction.value),
            "correct": ok, "depth": step.decision.depth.value, "reason": step.decision.reason,
            "confidence": prediction.confidence, "seconds": step.decision.cost_seconds,
            "load_seconds": sum(timing["load_duration"] for timing in timings),
            "disagreement": step.decision.disagreement,
        })
    summary = {
        "arm": name,
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "accuracy_by_kind": {
            kind: sum(r["correct"] for r in rows if r["kind"] == kind)
            / max(1, sum(r["kind"] == kind for r in rows))
            for kind in ("easy", "hard")
        },
        "deep_share": sum(row["depth"] == "deep" for row in rows) / len(rows),
        "mean_confidence": sum(row["confidence"] for row in rows) / len(rows),
        "call_seconds": sum(row["seconds"] for row in rows),
        "load_seconds": sum(row["load_seconds"] for row in rows),
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps(summary), flush=True)
    return {**summary, "steps": rows}


class NeedModel:
    """Asks a real model to answer or state what information it lacks."""

    def __init__(self, base_url: str, model: str, num_ctx: int) -> None:
        self.base_url, self.model, self.num_ctx = base_url, model, num_ctx
        self.raw: list[dict] = []

    async def propose(self, context):
        known = [o["result"] for o in context.observations if isinstance(o, dict) and "result" in o]
        capabilities = sorted({tool.capability for tool in context.tools})
        prompt = (
            f"Question: {context.task}\n"
            f"Gathered information: {known or 'none'}\n"
            f"Available capabilities: {capabilities}\n"
            "If the gathered information answers the question, give the answer. Otherwise say what "
            "you need. Never guess. Reply with JSON only: "
            '{"answer": "<answer or empty>", "need": "<missing information or empty>", '
            '"capability": "<one available capability or empty>", '
            '"expected_information_gain": <0 to 1>, "confidence": <0 to 1>}'
        )
        parsed, _ = await asyncio.to_thread(generate, self.base_url, self.model, prompt, self.num_ctx)
        self.raw.append(parsed)
        needs = ()
        question = str(parsed.get("need") or "").strip()
        if question:
            needs = (InformationNeedProposal(
                question,
                expected_information_gain=unit(parsed.get("expected_information_gain")),
                preferred_capabilities=(str(parsed.get("capability") or ""),),
            ),)
        return CognitiveProposal(information_needs=needs, confidence=unit(parsed.get("confidence")))


class Allow:
    def authorize(self, state, action):
        return action.action_id == "lookup"


class Lookup:
    def __init__(self, value: str) -> None:
        self.value = value

    async def execute(self, action):
        return self.value


async def seeking_probe(base_url: str, model: str, num_ctx: int, trials: int) -> dict:
    services = ["billing", "search", "auth", "metrics", "queue", "mailer", "cache", "gateway"]
    rng = random.Random(11)
    rows = []
    for name in services[:trials]:
        port = str(rng.randint(2000, 9000))
        cognition = NeedModel(base_url, model, num_ctx)
        runtime = UnifiedCognitiveRuntime(
            cognition,
            tools=ToolRegistry((ToolSpec("lookup", "read_config"),)),
            authorizer=Allow(),
            executor=Lookup(f"the {name} service listens on port {port}"),
            seeker=InformationSeeker(),
        )
        question = f"Which port does the {name} service listen on?"
        first = await runtime.step(question)
        await runtime.step(question)
        rows.append({
            "service": name,
            "sought": first.sought_question is not None,
            "answered": port in str(cognition.raw[-1].get("answer", "")),
            "responses": cognition.raw,
        })
    summary = {
        "trials": len(rows),
        "sought": sum(row["sought"] for row in rows),
        "answered_after_seeking": sum(row["sought"] and row["answered"] for row in rows),
    }
    print(json.dumps(summary), flush=True)
    return {**summary, "rows": rows}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--fast", default="qwen2.5:0.5b")
    parser.add_argument("--deep", default="qwen2.5:3b")
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--deep-reason", action="store_true", help="deep model reasons before answering")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prepare_model(args.base_url, args.deep, args.num_ctx)  # refuses if the larger model cannot fit
    tasks = build_tasks(args.tasks, args.seed)
    arms = []
    for name, allocator, agreement in (
        ("fixed_fast", FixedDepthAllocator(Depth.FAST), None),
        ("fixed_deep", FixedDepthAllocator(Depth.DEEP), None),
        ("adaptive", AdaptiveDepthAllocator(), None),
        ("agreement", AdaptiveDepthAllocator(), answer_key),
    ):
        fast = AnswerModel(args.base_url, args.fast, args.num_ctx)
        deep = AnswerModel(args.base_url, args.deep, args.num_ctx, reason=args.deep_reason)
        arms.append(await run_arm(name, allocator, tasks, fast, deep, agreement))
    probes = {
        model: await seeking_probe(args.base_url, model, args.num_ctx, args.trials)
        for model in (args.fast, args.deep)
    }
    with open(args.out, "w") as handle:
        json.dump({"config": vars(args), "arms": arms, "seeking_probe": probes}, handle, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
