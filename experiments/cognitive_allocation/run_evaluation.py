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
import math
import os
import random
import re
import subprocess
import time
from dataclasses import replace

from experiments.cognitive_allocation.run_incident import (
    FAULTS,
    KINDS,
    NAMES,
    SERVICES,
    Allow,
    Lookup,
    agreement_key,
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
from nsa.runtime.allocation import AdaptiveDepthAllocator, Depth, FixedDepthAllocator
from nsa.runtime.anticipation import AnticipatoryController
from nsa.runtime.focus import CognitiveFocus
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.persistent_progress import ProgressSignal
from nsa.runtime.persistent_strategy import GeometricStrategySelector
from nsa.runtime.prompt_context import render_context
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.state_contracts import (
    MemoryKind,
    MemoryRecord,
    MemoryValidation,
    PredictionOutcome,
)
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

SHAPES = ("direct", "two_hop", "stale", "healthy")
NO_FAULT = "no fault"
PERSISTENT_ARMS = ("persistent_retrieval", "persistent_adaptive")
SEEKER_ARMS = ("deep_low_gain", "deep_low_gain_checked")
LINKED_ARMS = ("linked_retrieval_deep", "linked_retrieval_deep_checked")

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


def offline_response(prompt: str) -> dict:
    """Functional stand-in for the three-dependency task, using only visible text."""
    task = re.match(r"Task: The (.+?) service is failing", prompt)
    if not task:
        return {}
    service = task[1]
    links = dict(re.findall(r"^- The (.+?) service depends on the (.+?) service\.$", prompt, re.MULTILINE))
    service = links.get(service, service)
    parts = re.findall(rf"^- The {re.escape(service)} service depends on ([\w-]+)\.$", prompt, re.MULTILINE)
    reports = dict(re.findall(r"(?:^(?:Observation: )?|; )([\w-]+): (healthy|UNHEALTHY)\b", prompt, re.MULTILINE))
    for part in parts:
        if reports.get(part) == "UNHEALTHY":
            return {"answer": part}
    missing = [part for part in parts if part not in reports]
    if missing:
        limit = 1 if "prefer checking one component" in prompt else 3
        return {"lookup": " ".join(missing[:limit]), "reasoning": "Check unreported dependencies"}
    return {"answer": NO_FAULT} if len(set(parts)) == 3 else {}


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
        control = context.metadata.get("runtime_context", {})
        recommendation = control.get("strategy_recommendation")
        if recommendation:
            count = "one component" if recommendation["strategy"] == "single" else "up to three components"
            history += f"\nIf another lookup is needed, prefer checking {count} at a time."
        if context.metadata.get("anticipation", {}).get("anomalous"):
            history += "\nThe recent pattern changed. Recheck the dependencies against the evidence."
        if any(isinstance(o, dict) and o.get("kind") == "rejected_answer" for o in context.observations):
            history += "\nYour earlier answer was rejected: the lookups did not support it. Look up first."
        goal = context.metadata.get("current_goal")
        working = '"reasoning": "<work it out step by step>", ' if self.reason else ""
        instructions = (
            "If a lookup result shows an UNHEALTHY component the service depends on, answer with "
            "its exact name. If every component it depends on was looked up and is healthy, answer "
            f'"{NO_FAULT}". Otherwise ask to look up the dependencies not yet checked, naming them '
            "exactly. Never guess.\n"
            f'Reply with JSON only: {{{working}"answer": "<component name, {NO_FAULT}, or empty>", '
            '"lookup": "<question naming components, or empty>", '
            '"expected_information_gain": <0 to 1>, "goal": "<your next action in a few words>"}'
        )
        if getattr(self.args, "shared_context", False):
            prompt = render_context(context, instructions)
        else:
            prompt = (
                f"Task: {context.task}\n"
                f"Memory:\n{memory or '(none)'}\n"
                f"{history}\n"
                + (f"Current goal: {goal['goal']}\n" if goal else "")
                + "\n" + instructions
            )
        temperature, seed = (0.8, 8) if context.metadata.get("sample") == 1 else (0.0, 7)
        replies = getattr(self.args, "replies", None)
        key = (self.model, prompt, temperature, seed)
        if getattr(self.args, "offline", False):
            parsed = offline_response(prompt)
        elif replies is not None and key in replies:
            parsed = replies[key]
        else:
            parsed, _ = await asyncio.to_thread(
                generate, self.args.base_url, self.model, prompt, self.args.num_ctx,
                400 if self.reason else 200, temperature, seed,
            )
            if replies is not None:
                replies[key] = parsed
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
    persistent = name in PERSISTENT_ARMS
    adaptive = name == "persistent_adaptive"
    linked = name in LINKED_ARMS
    parts_off = None if persistent or linked else ARMS["full" if name in SEEKER_ARMS else name]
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
        "retriever": None, "focus": None,  # on by default in the runtime; arms add them back
    }
    retriever = MemoryRetriever(max_records=5, embed=embed, linked=linked)
    if plain:
        model = deep
        if name == "retrieval_deep" or persistent or linked:
            options["retriever"] = retriever
        if adaptive:
            options["anticipator"] = AnticipatoryController(history_window=1, max_horizon=1, minimum_patterns=1)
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
    if name in SEEKER_ARMS:
        options.update(allocator=FixedDepthAllocator(Depth.DEEP), agreement=None,
                       seeker=InformationSeeker(min_gain=0.0, retry_after=8))
    options.update(overrides or {})  # diagnosis variants; see run_diagnosis.py
    if persistent or getattr(args, "governed", False):
        runtime = await governed_runtime(model, options, lookup, records)
    else:
        runtime = UnifiedCognitiveRuntime(model, **options)
    task = f"The {case['service']} service is failing. Which component it depends on is unhealthy?"
    answer, steps, depths, rejections = "", 0, [], 0
    started = time.perf_counter()

    async def observe_step(_state, step):
        nonlocal answer, rejections
        if step.decision is not None:
            depths.append(step.decision.depth.value)
        if (plain or "seeker" in parts_off) and step.action_executed:
            await runtime.add_observation({"result": step.action_result})
        prediction = step.proposal.predictions[0]
        answer = str(prediction.value)
        if step.supported is False:
            answer, rejections = "", rejections + 1
        if answer and step.decision is not None:
            await runtime.record_prediction_outcome(PredictionOutcome(
                prediction.metadata["prediction_id"], time.time(), (1.0,),
                float(answer != case["expected"]),
            ))
        return bool(answer)

    metrics = {}
    if persistent:
        reports = set()
        anomalies = 0

        def progress(state, step):
            nonlocal anomalies
            anomalies += int(step.anticipation is not None and step.anticipation.anomalous)
            current = {
                report.strip() for report in str(step.action_result).split(";")
                if step.action_executed and ": " in report
            }
            added = len(current - reports)
            reports.update(current)
            return ProgressSignal(
                cycle=state.cycle_count, evidence_added=added,
                strategy="batch" if len(current) > 1 else "single",
                strategy_reward=added / 3 if current else None,
            )

        runner = PersistentCognitionRunner(
            runtime, PersistentGoal(case["id"], task), is_complete=observe_step,
            progress_evaluator=progress if adaptive else None,
            strategy_selector=GeometricStrategySelector(("single", "batch")) if adaptive else None,
            max_consecutive_errors=1,
        )
        result = await runner.run(max_cycles=args.max_steps)
        if result.status == "failed":
            raise RuntimeError(result.checkpoint.last_error)
        steps = result.cycles_run
        metrics["goal_status"] = result.status
        if adaptive:
            metrics.update(anomalies=anomalies, unique_reports=len(reports))
    else:
        for steps in range(1, args.max_steps + 1):
            step = await runtime.step(task)
            if await observe_step(None, step):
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
        **metrics,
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


def _split(seeds):
    splits = set()
    for seed in seeds:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        splits.add("development" if seed < 100 else "held_out")
    if len(splits) > 1:
        raise ValueError("cannot mix development and held-out seeds")
    return next(iter(splits), None)


def _validated_groups(runs, per_shape=None):
    groups: dict[str, dict[int, dict[str, dict]]] = {}
    suites = {}
    owners = {}
    for run in runs:
        arm, seed = run["arm"], run["seed"]
        by_seed = groups.setdefault(arm, {})
        if seed in by_seed:
            raise ValueError(f"duplicate run for {arm} seed {seed}")
        cases = {}
        for row in run["rows"]:
            key = row.get("id")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"invalid case id for {arm} seed {seed}")
            if key in cases or owners.setdefault(key, seed) != seed:
                raise ValueError(f"duplicate case id {key} in {arm} seed {seed}")
            if row.get("shape") not in SHAPES:
                raise ValueError(f"invalid shape for {key}")
            answer, correct = row.get("answer"), row.get("correct")
            if not isinstance(answer, str) or type(correct) is not bool or (correct and not answer):
                raise ValueError(f"invalid answer or correctness for {key}")
            if "expected" in row:
                expected = row["expected"]
                if not isinstance(expected, str) or not expected.strip() or correct != (answer == expected):
                    raise ValueError(f"inconsistent expected label or correctness for {key}")
            for field in ("fast_calls", "deep_calls"):
                if type(row.get(field)) is not int or row[field] < 0:
                    raise ValueError(f"invalid {field} for {key}")
            seconds = row.get("seconds")
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"invalid seconds for {key}")
            cases[key] = row
        if not cases:
            raise ValueError(f"empty suite for {arm} seed {seed}")
        suite = {key: (row["shape"], row.get("expected")) for key, row in cases.items()}
        if suites.setdefault(seed, suite) != suite:
            raise ValueError(f"mismatched case IDs, shapes or expected labels for {arm} seed {seed}")
        if per_shape is not None and any(
            sum(row["shape"] == shape for row in cases.values()) != per_shape for shape in SHAPES
        ):
            raise ValueError(f"incomplete or unbalanced suite for {arm} seed {seed}")
        by_seed[seed] = cases
    return groups


def _metrics(values):
    correct = sum(row["correct"] for row in values)
    unanswered = sum(not row["answer"] for row in values)
    fast = sum(row["fast_calls"] for row in values)
    deep = sum(row["deep_calls"] for row in values)
    return {
        "cases": len(values), "correct": correct, "accuracy": correct / len(values),
        "wrong_answers": len(values) - correct - unanswered, "no_answer": unanswered,
        "fast_calls": fast, "deep_calls": deep, "calls": fast + deep,
        "seconds": sum(row["seconds"] for row in values),
    }


def summarize(runs: list[dict], baseline: str = "plain_deep", *, per_shape=None) -> list[dict]:
    """Describe all saved rows, but compare only whole, validated seed groups."""
    split = _split(run["seed"] for run in runs)
    groups = _validated_groups(runs, per_shape)
    reference = groups.get(baseline, {})
    seeds = {run["seed"] for run in runs}
    out = []
    for name, by_seed in groups.items():
        values = [row for cases in by_seed.values() for row in cases.values()]
        metrics = _metrics(values)
        entry = {
            "arm": name, "split": split, "seeds": sorted(by_seed),
            "missing_seeds": sorted(seeds - by_seed.keys()), **metrics,
            "interval": wilson(metrics["correct"], len(values)),
            "by_shape": {
                shape: sum(r["correct"] for r in values if r["shape"] == shape)
                / max(1, sum(r["shape"] == shape for r in values))
                for shape in SHAPES
            },
        }
        shared = sorted(by_seed.keys() & reference.keys())
        if name != baseline and shared:
            keys = [(seed, key) for seed in shared for key in sorted(by_seed[seed])]
            mine = {key: by_seed[seed][key]["correct"] for seed, key in keys}
            theirs = {key: reference[seed][key]["correct"] for seed, key in keys}
            test = mcnemar_exact(mine, theirs)
            entry["vs_baseline"] = {
                "paired_seeds": shared, "paired_cases": test["paired"],
                "arm_only_seeds": sorted(by_seed.keys() - reference.keys()),
                "baseline_only_seeds": sorted(reference.keys() - by_seed.keys()),
                "wins": test["only_first"], "losses": test["only_second"],
                "arm_metrics": _metrics([by_seed[seed][key] for seed, key in keys]),
                "baseline_metrics": _metrics([reference[seed][key] for seed, key in keys]),
                "difference": paired_difference(list(mine.values()), list(theirs.values())),
                "p": test["p"],
            }
        elif name != baseline:
            entry["comparison_unavailable"] = "no shared seeds" if reference else "baseline missing"
        out.append(entry)
    compared = [e for e in out if "vs_baseline" in e]
    for entry, p in zip(compared, holm(e["vs_baseline"]["p"] for e in compared)):
        entry["vs_baseline"]["p_holm"] = p
    return out


def evaluation_report(config, runs):
    arms = {run["arm"] for run in runs}
    baseline = "plain_deep"
    if arms.intersection((*PERSISTENT_ARMS, *SEEKER_ARMS, *LINKED_ARMS)) and baseline not in arms:
        baseline = "retrieval_deep" if "retrieval_deep" in arms else "persistent_retrieval"
    return {
        "config": config, "runs": runs, "baseline": baseline if baseline in arms else None,
        "split": _split(run["seed"] for run in runs),
        "summary": summarize(runs, baseline, per_shape=config.get("per_shape")),
    }


def _load_report(path):
    with open(path) as handle:
        return json.load(handle)


def _save_report(path, report, *, exclusive=False):
    target = path if exclusive else path + ".tmp"
    with open(target, "x" if exclusive else "w") as handle:
        json.dump(report, handle, indent=1)
    if not exclusive:
        os.replace(target, path)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--fast", default="qwen2.5:0.5b")
    parser.add_argument("--deep", default="qwen2.5:3b")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--per-shape", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=5)
    choices = [*ARMS, *PERSISTENT_ARMS, *SEEKER_ARMS, *LINKED_ARMS]
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=choices)
    parser.add_argument("--governed", action="store_true", help="run through the governance kernel")
    parser.add_argument("--shared-context", action="store_true", help="show state with render_context")
    parser.add_argument("--offline", action="store_true", help="development functional comparison only")
    parser.add_argument("--reuse-replies", action="store_true",
                        help="answer identical requests identically across arms; timings become incomparable")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if set(args.arms).intersection(PERSISTENT_ARMS) and not args.governed:
        parser.error("persistent arms require --governed for all comparison arms")

    config = {k: v for k, v in vars(args).items()
              if k not in ("out", "arms", "seeds", "offline")
              and (k not in ("governed", "reuse_replies", "shared_context") or v)}
    if args.offline:
        if any(seed >= 100 for seed in args.seeds):
            parser.error("--offline requires development seeds below 100")
        if os.path.lexists(args.out):
            parser.error("--offline requires a new output path")
        config = {"offline": True, "purpose": "functional comparison only", "model": "prompt-rules-v1",
                  "retrieval": "lexical", "governed": args.governed, "per_shape": args.per_shape,
                  "max_steps": args.max_steps}
    if args.reuse_replies and (args.offline or os.path.lexists(args.out)):
        parser.error("--reuse-replies needs a live model and a new output path")
    args.replies = {} if args.reuse_replies else None
    runs: list[dict] = []
    if not args.offline and os.path.exists(args.out):
        saved = await asyncio.to_thread(_load_report, args.out)
        if saved["config"] != config:
            raise SystemExit(f"{args.out} was produced with a different configuration")
        runs = saved["runs"]
    if args.per_shape < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--per-shape must be positive and --seeds must be unique")
    try:
        _split([*args.seeds, *(run["seed"] for run in runs)])
        _validated_groups(runs, args.per_shape)
    except ValueError as error:
        parser.error(str(error))
    done = {(run["arm"], run["seed"]) for run in runs}
    revision = await asyncio.to_thread(
        subprocess.run, ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
    )
    commit = revision.stdout.strip()

    embed = None
    if not args.offline:
        from nsa.runtime.embedders import TransformersEmbedder

        prepare_model(args.base_url, args.deep, args.num_ctx)
        embed = TransformersEmbedder()
    # Seed by seed, so that stopping early leaves every arm with the same cases.
    for seed in args.seeds:
        for name in [n for n in choices if n in args.arms]:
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
            if not args.offline:
                await asyncio.to_thread(_save_report, args.out, evaluation_report(config, runs))
            print(f"{name} seed {seed}: {sum(r['correct'] for r in rows)}/{len(rows)} "
                  f"in {sum(r['seconds'] for r in rows):.0f}s", flush=True)
    report = evaluation_report(config, runs)
    if args.offline:
        await asyncio.to_thread(_save_report, args.out, report, exclusive=True)
    for entry in report["summary"]:
        print(json.dumps(entry))


if __name__ == "__main__":
    asyncio.run(main())
