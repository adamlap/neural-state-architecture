"""End-to-end incident diagnosis: plain runtime against everything switched on.

Each scenario names a failing service. Memory records which three components it
depends on, among records for many other services. One of the three is
unhealthy, and only a lookup tool can say which. The task is to name it.

Arms ending in ``_checked`` also reject answers that no lookup supports.
Every arm uses the same prompt and tool. Plain arms show all memory and execute
whatever the model asks to look up (the harness records the result as an
observation). Full arms add agreement routing, retrieval, goal focus and
InformationSeeker.

    python -m experiments.cognitive_allocation.run_incident --out results/x.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

from experiments.cognitive_allocation.run_ollama import generate, unit
from experiments.research_common.memory_guard import prepare_model
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.allocation import AdaptiveDepthAllocator
from nsa.runtime.embedders import TransformersEmbedder
from nsa.runtime.focus import CognitiveFocus
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.state_contracts import (
    MemoryKind, MemoryRecord, MemoryValidation, PredictionOutcome,
)
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

SERVICES = [
    "checkout", "billing", "mailer", "search", "metrics", "uploads", "payments", "chat",
    "catalog", "shipping", "audit", "scheduler", "profile", "pricing", "inventory", "webhooks",
]
KINDS = ["database", "cache", "queue", "proxy", "worker", "store"]
NAMES = [
    "amber", "basil", "cedar", "dahlia", "elm", "fern", "ginger", "hazel", "iris", "juniper",
    "kelp", "laurel", "maple", "nettle", "olive", "poppy", "quince", "rowan", "sage", "thyme",
    "umber", "violet", "willow", "yarrow",
]
FAULTS = [
    "disk is full", "connection pool is exhausted", "certificate has expired",
    "process is crash looping", "memory is exhausted",
]


def build_world(seed: int, scenarios: int):
    """One dependency map shared by all scenarios, and one fault per scenario."""
    rng = random.Random(seed)
    components = [f"{name}-{kind}" for name in NAMES for kind in KINDS]
    rng.shuffle(components)
    depends = {service: [components.pop() for _ in range(3)] for service in SERVICES}
    records = []
    for service, parts in depends.items():
        for part in parts:
            records.append(MemoryRecord(
                f"m{len(records)}", MemoryKind.SEMANTIC,
                f"The {service} service depends on {part}.", "inventory", 0.9,
                MemoryValidation.VERIFIED, float(len(records)), evidence_ids=("inv",),
            ))
    rng.shuffle(records)
    cases = []
    for service in SERVICES[:scenarios]:
        cases.append({"service": service, "parts": depends[service],
                      "culprit": rng.choice(depends[service]), "fault": rng.choice(FAULTS)})
    return records, cases, [part for parts in depends.values() for part in parts]


class Lookup:
    """Reports the health of each component named in the question."""

    def __init__(self, components, case) -> None:
        self.components, self.case = components, case
        self.calls = 0

    async def execute(self, action):
        self.calls += 1
        question = str(action.payload.get("question", "")).casefold()
        named = [part for part in self.components if part in question]
        if not named:
            return "no component named; ask about specific components by their exact name"
        return "; ".join(
            f"{part}: {'UNHEALTHY, ' + self.case['fault'] if part == self.case['culprit'] else 'healthy'}"
            for part in named[:3]
        )


class Diagnoser:
    def __init__(self, base_url, model, num_ctx, components, *, reason: bool, plain: bool) -> None:
        self.components = frozenset(components)
        self.base_url, self.model, self.num_ctx = base_url, model, num_ctx
        self.reason, self.plain = reason, plain
        self.calls = 0

    async def propose(self, context):
        self.calls += 1
        memory = "\n".join(f"- {record.content}" for record in context.state.memory)
        gathered = "\n".join(
            f"- {item['result']}" for item in context.observations
            if isinstance(item, dict) and "result" in item
        )
        if any(isinstance(item, dict) and item.get("kind") == "rejected_answer" for item in context.observations):
            gathered += "\n- Your earlier answer was rejected: no lookup showed it unhealthy. Look it up first."
        goal = context.metadata.get("current_goal")
        working = '"reasoning": "<work it out step by step>", ' if self.reason else ""
        prompt = (
            f"Task: {context.task}\n"
            f"Memory:\n{memory or '(none)'}\n"
            f"Lookup results so far:\n{gathered or '(none)'}\n"
            + (f"Current goal: {goal['goal']}\n" if goal else "")
            + "\nIf a lookup result shows an UNHEALTHY component the service depends on, answer with "
            "its exact name. Otherwise ask to look up the dependencies not yet checked, naming them "
            "exactly. Never guess.\n"
            f'Reply with JSON only: {{{working}"answer": "<component name or empty>", '
            '"lookup": "<question naming components, or empty>", '
            '"expected_information_gain": <0 to 1>, "goal": "<your next action in a few words>"}'
        )
        temperature, seed = (0.8, 8) if context.metadata.get("sample") == 1 else (0.0, 7)
        parsed, _ = await asyncio.to_thread(
            generate, self.base_url, self.model, prompt, self.num_ctx,
            400 if self.reason else 200, temperature, seed,
        )
        answer = str(parsed.get("answer") or "").strip().casefold()
        # "none" and other filler are not answers.
        answer = answer if answer in self.components else ""
        question = str(parsed.get("lookup") or "").strip()
        needs, actions = (), ()
        if question and not answer:
            gain = unit(parsed.get("expected_information_gain"))
            if self.plain:
                actions = (ActionCandidate(
                    "lookup", payload={"question": question}, required_capabilities=("read",),
                ),)
            else:
                needs = (InformationNeedProposal(
                    question, expected_information_gain=gain, preferred_capabilities=("read",),
                ),)
        text = str(parsed.get("goal") or "").strip()
        return CognitiveProposal(
            predictions=(Prediction(answer, metadata={"prediction_id": f"p{context.state.revision}"}),),
            information_needs=needs,
            action_candidates=actions,
            goal_updates=({"goal": text, "priority": 0.5},) if text else (),
        )


def lookup_supports(proposal, observations):
    """An answer stands only if a lookup reported that component unhealthy."""
    answer = str(proposal.predictions[0].value)
    if not answer:
        return None
    return any(
        f"{answer}: UNHEALTHY" in str(item.get("result", ""))
        for item in observations if isinstance(item, dict)
    )


def agreement_key(proposal):
    """Two samples agree if they answer alike, or ask about the same components."""
    answer = str(proposal.predictions[0].value)
    if answer:
        return "answer", answer
    asked = [a.payload["question"] for a in proposal.action_candidates]
    asked += [need.question for need in proposal.information_needs]
    named = frozenset(
        word.strip(".,?!'\"") for text in asked for word in text.casefold().split() if "-" in word
    )
    return ("lookup", named) if named else None


class Allow:
    def authorize(self, state, action):
        return action.action_id == "lookup"


async def run_arm(name, args, records, cases, components, embed) -> dict:
    plain = name.startswith("plain")
    checked = name.endswith("_checked")
    base = name.removesuffix("_checked")
    rows = []
    # Outcome history persists across scenarios, as it would in a long-running system.
    history: dict = {}
    for case in cases:
        lookup = Lookup(components, case)
        fast = Diagnoser(args.base_url, args.fast, args.num_ctx, components, reason=False, plain=plain)
        deep = Diagnoser(args.base_url, args.deep, args.num_ctx, components, reason=True, plain=plain)
        options = {
            "tools": ToolRegistry((ToolSpec("lookup", "read"),)),
            "authorizer": Allow(), "executor": lookup,
            "initial_state": CognitiveRuntimeState(memory=tuple(records), **history),
            "evidence": lookup_supports if checked else None,
        }
        if plain:
            model = deep if base == "plain_deep" else fast
        else:
            model = fast
            options.update(
                deep_model=deep, allocator=AdaptiveDepthAllocator(), agreement=agreement_key,
                focus=CognitiveFocus(), seeker=InformationSeeker(),
                retriever=None if base == "full_no_retrieval" else MemoryRetriever(max_records=5, embed=embed),
            )
        runtime = UnifiedCognitiveRuntime(model, **options)
        task = f"The {case['service']} service is failing. Which component it depends on is unhealthy?"
        answer, steps, depths, reasons, rejections = "", 0, [], [], 0
        started = time.perf_counter()
        for steps in range(1, args.max_steps + 1):
            step = await runtime.step(task)
            if step.decision is not None:
                depths.append(step.decision.depth.value)
                reasons.append(step.decision.reason)
            if plain and step.action_executed:
                await runtime.add_observation({"result": step.action_result})
            prediction = step.proposal.predictions[0]
            answer = str(prediction.value)
            if step.supported is False:
                answer, rejections = "", rejections + 1
            if answer:
                if step.decision is not None:
                    await runtime.record_prediction_outcome(PredictionOutcome(
                        prediction.metadata["prediction_id"], time.time(), (1.0,),
                        float(answer != case["culprit"]),
                    ))
                break
        state = runtime.state
        if not plain:
            history = {key: getattr(state, key) for key in (
                "decision_count", "fast_performance", "deep_performance", "agreed_performance",
            )}
        rows.append({
            "service": case["service"], "culprit": case["culprit"], "answer": answer,
            "correct": answer == case["culprit"], "steps": steps, "lookups": lookup.calls,
            "fast_calls": fast.calls, "deep_calls": deep.calls, "depths": depths, "reasons": reasons, "rejections": rejections,
            "seconds": time.perf_counter() - started,
        })
    summary = {
        "arm": name,
        "correct": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
        "wrong_answers": sum(bool(r["answer"]) and not r["correct"] for r in rows),
        "no_answer": sum(not r["answer"] for r in rows),
        "lookups": sum(r["lookups"] for r in rows),
        "rejections": sum(r["rejections"] for r in rows),
        "fast_calls": sum(r["fast_calls"] for r in rows),
        "deep_calls": sum(r["deep_calls"] for r in rows),
        "seconds": sum(r["seconds"] for r in rows),
    }
    print(json.dumps(summary), flush=True)
    return {**summary, "rows": rows}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--fast", default="qwen2.5:0.5b")
    parser.add_argument("--deep", default="qwen2.5:3b")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--scenarios", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--arms", nargs="+", default=["plain_fast", "plain_deep", "full", "full_no_retrieval"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    prepare_model(args.base_url, args.deep, args.num_ctx)
    records, cases, components = build_world(args.seed, args.scenarios)
    embed = TransformersEmbedder()
    arms = []
    for name in args.arms:
        arms.append(await run_arm(name, args, records, cases, components, embed))
        with open(args.out, "w") as handle:
            json.dump({"config": vars(args), "arms": arms}, handle, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
