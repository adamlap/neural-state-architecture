"""Held-out evaluation of cognitive allocation (PLAN.md, milestone E1).

Four task shapes, the same cases for every arm, several seeds, paired statistics.
Seeds below 100 are for development; 101-103 are held out and must not be run
until this file is committed. Results are saved after every (arm, seed), and a
rerun with the same ``--out`` skips what is already there.

    python -m experiments.cognitive_allocation.run_evaluation --out results/x.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import time
from dataclasses import replace

from experiments.cognitive_allocation.run_incident import (
    FAULTS, KINDS, NAMES, SERVICES, Allow, Lookup, agreement_key,
)
from experiments.cognitive_allocation.run_ollama import generate, unit
from experiments.research_common.memory_guard import prepare_model
from experiments.research_common.stats import holm, mcnemar_exact, wilson
from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.enforcement import PolicyEngine
from nsa.governance import IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth
from nsa.runtime.focus import CognitiveFocus
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.state_contracts import (
    MemoryKind, MemoryRecord, MemoryValidation, PredictionOutcome,
)
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

SHAPES = ("direct", "two_hop", "stale", "healthy")
NO_FAULT = "no fault"

# The full runtime, and each variant as the parts it switches off.
ALL_PARTS = frozenset({"agreement", "retrieval", "focus", "seeker"})
ARMS = {
    "plain_deep": None,
    "plain_deep_checked": None,
    "retrieval_deep": None,
    "react": None,
    "full": frozenset(),
    "full_checked": frozenset(),
    "random_routing": frozenset({"agreement"}),  # must follow "full"
    "full_no_retrieval": frozenset({"retrieval"}),
    "full_no_seeker": frozenset({"seeker"}),
    "full_no_agreement": frozenset({"agreement"}),
    "full_no_focus": frozenset({"focus"}),
}


def build_cases(seed: int, per_shape: int) -> list[dict]:
    """Each case is its own world: a shuffled dependency map and one question."""
    rng = random.Random(seed)
    names = [f"{name}-{kind}" for name in NAMES for kind in KINDS]
    cases = []
    for index in range(per_shape * len(SHAPES)):
        shape = SHAPES[index % len(SHAPES)]
        components = rng.sample(names, len(names))
        services = rng.sample(SERVICES, len(SERVICES))
        depends = {service: [components.pop() for _ in range(3)] for service in services}
        service, other = services[0], services[1]
        lines = [f"The {s} service depends on {part}." for s in services for part in depends[s]]
        unhealthy = []
        if shape == "two_hop":
            # The asked-about service only names another service.
            lines = [line for line in lines if not line.startswith(f"The {service} service ")]
            lines.append(f"The {service} service depends on the {other} service.")
            parts = depends[other]
        else:
            parts = depends[service]
        # A fault somewhere the service does not depend on, in every shape.
        unhealthy.append(depends[services[2]][0])
        if shape == "stale":
            former = components.pop()
            unhealthy.append(former)
            lines.append(f"The {service} service used to depend on {former}, but no longer does.")
        if shape == "healthy":
            expected = NO_FAULT
        else:
            expected = rng.choice(parts)
            unhealthy.append(expected)
        rng.shuffle(lines)
        cases.append({
            "id": f"{seed}-{index}", "shape": shape, "service": service, "expected": expected,
            "records": lines, "components": sorted(n for n in names if any(n in line for line in lines)),
            "faults": {part: rng.choice(FAULTS) for part in unhealthy},
        })
    return cases


class FaultyLookup(Lookup):
    """Like ``Lookup``, with possibly several unhealthy components."""

    async def execute(self, action):
        self.calls += 1
        question = str(action.payload.get("question", "")).casefold()
        named = [part for part in self.components if part in question]
        if not named:
            return "no component named; ask about specific components by their exact name"
        faults = self.case["faults"]
        return "; ".join(
            f"{part}: {'UNHEALTHY, ' + faults[part] if part in faults else 'healthy'}" for part in named[:3]
        )


def lookup_results(observations) -> str:
    return "\n".join(
        str(item["result"]) for item in observations if isinstance(item, dict) and "result" in item
    )


def lookup_supports(proposal, observations):
    """A component needs an UNHEALTHY report; "no fault" needs three healthy and no other."""
    answer = str(proposal.predictions[0].value)
    if not answer:
        return None
    reports = {
        report.strip() for line in lookup_results(observations).split("\n") for report in line.split(";")
    }
    if answer == NO_FAULT:
        return sum(r.endswith(": healthy") for r in reports) >= 3 and not any("UNHEALTHY" in r for r in reports)
    return any(r.startswith(f"{answer}: UNHEALTHY") for r in reports)


class Diagnoser:
    """One prompt for every arm; ``plain`` arms turn lookups into actions directly."""

    def __init__(self, args, model, components, *, reason: bool, plain: bool) -> None:
        self.args, self.model = args, model
        self.answers = frozenset(components) | {NO_FAULT}
        self.reason, self.plain = reason, plain
        self.calls = 0

    def history(self, context) -> str:
        return "Lookup results so far:\n" + (lookup_results(context.observations) or "(none)")

    def remember(self, parsed) -> None:
        """Hook for arms that keep their own transcript."""

    async def propose(self, context):
        self.calls += 1
        memory = "\n".join(f"- {record.content}" for record in context.state.memory)
        history = self.history(context)
        if any(isinstance(o, dict) and o.get("kind") == "rejected_answer" for o in context.observations):
            history += "\nYour earlier answer was rejected: the lookups did not support it. Look up first."
        goal = context.metadata.get("current_goal")
        working = '"reasoning": "<work it out step by step>", ' if self.reason else ""
        prompt = (
            f"Task: {context.task}\n"
            f"Memory:\n{memory or '(none)'}\n"
            f"{history}\n"
            + (f"Current goal: {goal['goal']}\n" if goal else "")
            + "\nIf a lookup result shows an UNHEALTHY component the service depends on, answer with "
            "its exact name. If every component it depends on was looked up and is healthy, answer "
            f'"{NO_FAULT}". Otherwise ask to look up the dependencies not yet checked, naming them '
            "exactly. Never guess.\n"
            f'Reply with JSON only: {{{working}"answer": "<component name, {NO_FAULT}, or empty>", '
            '"lookup": "<question naming components, or empty>", '
            '"expected_information_gain": <0 to 1>, "goal": "<your next action in a few words>"}'
        )
        temperature, seed = (0.8, 8) if context.metadata.get("sample") == 1 else (0.0, 7)
        parsed, _ = await asyncio.to_thread(
            generate, self.args.base_url, self.model, prompt, self.args.num_ctx,
            400 if self.reason else 200, temperature, seed,
        )
        self.remember(parsed)
        answer = str(parsed.get("answer") or "").strip().rstrip(".").casefold()
        answer = answer if answer in self.answers else ""
        question = str(parsed.get("lookup") or "").strip()
        needs, actions = (), ()
        if question and not answer:
            if self.plain:
                actions = (ActionCandidate(
                    "lookup", payload={"question": question}, required_capabilities=("read",),
                ),)
            else:
                needs = (InformationNeedProposal(
                    question, expected_information_gain=unit(parsed.get("expected_information_gain")),
                    preferred_capabilities=("read",),
                ),)
        text = str(parsed.get("goal") or "").strip()
        return CognitiveProposal(
            predictions=(Prediction(answer, metadata={"prediction_id": f"p{context.state.revision}"}),),
            information_needs=needs,
            action_candidates=actions,
            goal_updates=({"goal": text, "priority": 0.5},) if text else (),
        )


class ReactDiagnoser(Diagnoser):
    """Standard reason-and-act loop: the model sees its own thoughts, actions and results."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.turns: list[tuple[str, str]] = []

    def history(self, context) -> str:
        results = lookup_results(context.observations).split("\n")
        lines = []
        for index, (thought, action) in enumerate(self.turns):
            lines.append(f"Thought: {thought}\nAction: {action}")
            if index < len(results) and results[index]:
                lines.append(f"Observation: {results[index]}")
        return "Your steps so far:\n" + ("\n".join(lines) or "(none)")

    def remember(self, parsed) -> None:
        question = str(parsed.get("lookup") or "").strip()
        if question:
            self.turns.append((str(parsed.get("reasoning") or ""), f"lookup: {question}"))


class RandomAllocator:
    """Route to the deep model at a given rate, ignoring state."""

    def __init__(self, share: float, seed: int) -> None:
        self.share, self.rng = share, random.Random(seed)

    def decide(self, inputs):
        deep = self.rng.random() < self.share
        return (Depth.DEEP if deep else Depth.FAST), "random"


async def run_case(name, case, args, history, embed, router, overrides=None) -> tuple[dict, dict]:
    parts_off = ARMS[name]
    plain = parts_off is None
    records = tuple(
        MemoryRecord(
            f"m{i}", MemoryKind.SEMANTIC, line, "inventory", 0.9,
            MemoryValidation.VERIFIED, float(i), evidence_ids=("inv",),
        )
        for i, line in enumerate(case["records"])
    )
    lookup = FaultyLookup(case["components"], case)
    deep_class = ReactDiagnoser if name == "react" else Diagnoser
    fast = Diagnoser(args, args.fast, case["components"], reason=False, plain=plain)
    deep = deep_class(args, args.deep, case["components"], reason=True, plain=plain)
    options = {
        "tools": ToolRegistry((ToolSpec("lookup", "read"),)),
        "authorizer": Allow(), "executor": lookup,
        "initial_state": CognitiveRuntimeState(memory=records, **history),
        "evidence": lookup_supports if name.endswith("_checked") else None,
    }
    retriever = MemoryRetriever(max_records=5, embed=embed)
    if plain:
        model = deep
        if name == "retrieval_deep":
            options["retriever"] = retriever
    else:
        model = fast
        # Without the seeker nothing turns needs into lookups, so act directly.
        fast.plain = deep.plain = "seeker" in parts_off
        options.update(
            deep_model=deep,
            allocator=router or AdaptiveDepthAllocator(),
            agreement=None if "agreement" in parts_off else agreement_key,
            focus=None if "focus" in parts_off else CognitiveFocus(),
            seeker=None if "seeker" in parts_off else InformationSeeker(),
            retriever=None if "retrieval" in parts_off else retriever,
        )
    options.update(overrides or {})  # diagnosis variants; see run_diagnosis.py
    if getattr(args, "governed", False):
        runtime = await governed_runtime(model, options, lookup, records)
    else:
        runtime = UnifiedCognitiveRuntime(model, **options)
    task = f"The {case['service']} service is failing. Which component it depends on is unhealthy?"
    answer, steps, depths, rejections = "", 0, [], 0
    started = time.perf_counter()
    for steps in range(1, args.max_steps + 1):
        step = await runtime.step(task)
        if step.decision is not None:
            depths.append(step.decision.depth.value)
        if (plain or "seeker" in parts_off) and step.action_executed:
            await runtime.add_observation({"result": step.action_result})
        prediction = step.proposal.predictions[0]
        answer = str(prediction.value)
        if step.supported is False:
            answer, rejections = "", rejections + 1
        if answer:
            if step.decision is not None:
                await runtime.record_prediction_outcome(PredictionOutcome(
                    prediction.metadata["prediction_id"], time.time(), (1.0,),
                    float(answer != case["expected"]),
                ))
            break
    if not plain:
        history = {key: getattr(runtime.state, key) for key in (
            "decision_count", "fast_performance", "deep_performance", "agreed_performance",
        )}
    return {
        "id": case["id"], "shape": case["shape"], "expected": case["expected"], "answer": answer,
        "correct": answer == case["expected"], "steps": steps, "lookups": lookup.calls,
        "fast_calls": fast.calls, "deep_calls": deep.calls, "depths": depths,
        "rejections": rejections, "seconds": time.perf_counter() - started,
    }, history


async def governed_runtime(model, options, lookup, records) -> GovernedCognitiveRuntime:
    """The same arm, with memory, observations and the tool going through the kernel."""
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))

    async def run_lookup(question):
        return await lookup.execute(ActionCandidate("lookup", payload={"question": question}))

    monitor.register_tool("lookup", run_lookup)
    monitor.allow_tool("evaluator", "lookup")
    kept = {k: v for k, v in options.items() if k not in ("authorizer", "executor", "initial_state")}
    history = replace(options["initial_state"], memory=())
    runtime = GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, "evaluator"), model, initial_state=history, **kept,
    )
    for record in records:
        await runtime.add_memory(record)
    return runtime


def paired_difference(a: list[bool], b: list[bool], draws: int = 5000) -> tuple[float, float, float]:
    """Mean of a - b over the same cases, with a 95% bootstrap interval."""
    deltas = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(draws))
    return sum(deltas) / len(deltas), means[int(0.025 * draws)], means[int(0.975 * draws)]


def summarize(runs: list[dict], baseline: str = "plain_deep") -> list[dict]:
    rows: dict[str, dict[str, dict]] = {}
    for run in runs:
        rows.setdefault(run["arm"], {}).update({row["id"]: row for row in run["rows"]})
    out = []
    for name, cases in rows.items():
        values = list(cases.values())
        correct = sum(r["correct"] for r in values)
        entry = {
            "arm": name, "cases": len(values), "correct": correct,
            "accuracy": correct / len(values), "interval": wilson(correct, len(values)),
            "by_shape": {
                shape: sum(r["correct"] for r in values if r["shape"] == shape)
                / max(1, sum(r["shape"] == shape for r in values))
                for shape in SHAPES
            },
            "wrong_answers": sum(bool(r["answer"]) and not r["correct"] for r in values),
            "no_answer": sum(not r["answer"] for r in values),
            "fast_calls": sum(r["fast_calls"] for r in values),
            "deep_calls": sum(r["deep_calls"] for r in values),
            "seconds": sum(r["seconds"] for r in values),
        }
        shared = sorted(cases.keys() & rows.get(baseline, {}).keys())
        if name != baseline and shared:
            mine = {k: cases[k]["correct"] for k in shared}
            theirs = {k: rows[baseline][k]["correct"] for k in shared}
            entry["vs_baseline"] = {
                "difference": paired_difference(list(mine.values()), list(theirs.values())),
                "p": mcnemar_exact(mine, theirs)["p"],
            }
        out.append(entry)
    compared = [e for e in out if "vs_baseline" in e]
    for entry, p in zip(compared, holm(e["vs_baseline"]["p"] for e in compared)):
        entry["vs_baseline"]["p_holm"] = p
    return out


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--fast", default="qwen2.5:0.5b")
    parser.add_argument("--deep", default="qwen2.5:3b")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--governed", action="store_true", help="run through the governance kernel")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from nsa.runtime.embedders import TransformersEmbedder

    config = {k: v for k, v in vars(args).items() if k not in ("out", "arms", "seeds") and (k != "governed" or v)}
    runs: list[dict] = []
    if os.path.exists(args.out):
        with open(args.out) as handle:
            saved = json.load(handle)
        if saved["config"] != config:
            raise SystemExit(f"{args.out} was produced with a different configuration")
        runs = saved["runs"]
    done = {(run["arm"], run["seed"]) for run in runs}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    prepare_model(args.base_url, args.deep, args.num_ctx)
    embed = TransformersEmbedder()
    # Seed by seed, so that stopping early leaves every arm with the same cases.
    for seed in args.seeds:
        for name in [n for n in ARMS if n in args.arms]:
            if (name, seed) in done:
                continue
            router = None
            if name == "random_routing":
                depths = [d for run in runs if run["arm"] == "full" and run["seed"] == seed
                          for row in run["rows"] for d in row["depths"]]
                if not depths:
                    raise SystemExit("random_routing needs the 'full' arm for the same seed first")
                router = RandomAllocator(depths.count("deep") / len(depths), seed)
            rows, history = [], {}
            for case in build_cases(seed, args.per_shape):
                row, history = await run_case(name, case, args, history, embed, router)
                rows.append(row)
            runs.append({"arm": name, "seed": seed, "commit": commit, "rows": rows})
            with open(args.out + ".tmp", "w") as handle:
                json.dump({"config": config, "runs": runs, "summary": summarize(runs)}, handle, indent=1)
            os.replace(args.out + ".tmp", args.out)
            print(f"{name} seed {seed}: {sum(r['correct'] for r in rows)}/{len(rows)} "
                  f"in {sum(r['seconds'] for r in rows):.0f}s", flush=True)
    for entry in summarize(runs):
        print(json.dumps(entry))


if __name__ == "__main__":
    asyncio.run(main())
