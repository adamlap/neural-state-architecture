"""Measure memory retrieval and goal focus on live Ollama models.

Three probes, each a small generated set:

* retrieval: answer questions from 65 memory records, with all of them, the
  retrieved ones, or none. Some questions deliberately paraphrase the records.
* selection: name the highest-priority goal among 30, with and without focus.
* duplication: restate goals over eight cycles of one incident and count how
  many entries accumulate.

    python -m experiments.cognitive_allocation.run_memory_goals --out results/x.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time

from experiments.cognitive_allocation.run_ollama import generate, unit
from experiments.research_common.memory_guard import prepare_model
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.embedders import DEFAULT_MODEL, TransformersEmbedder
from nsa.runtime.focus import CognitiveFocus
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

# Service name and a paraphrase sharing no words with it.
SERVICES = [
    ("billing", "invoicing"), ("mailer", "email dispatch"), ("auth", "login"),
    ("search", "lookup index"), ("metrics", "telemetry"), ("queue", "job backlog"),
    ("cache", "fast store"), ("gateway", "front door"), ("reports", "analytics exports"),
    ("uploads", "file intake"), ("payments", "card charging"), ("chat", "messaging"),
    ("catalog", "product listing"), ("shipping", "delivery tracking"), ("audit", "compliance trail"),
    ("scheduler", "cron runner"), ("profile", "account details"), ("pricing", "rate calculator"),
    ("inventory", "stock levels"), ("webhooks", "callback sender"),
]
TEAMS = ["otter", "falcon", "badger", "heron", "lynx", "marten", "puffin", "gecko"]
REGIONS = ["frankfurt", "dublin", "oregon", "sydney", "mumbai"]


def build_memory(seed: int):
    rng = random.Random(seed)
    records, facts = [], {}
    ports = rng.sample(range(2000, 9000), len(SERVICES))
    for index, (name, _) in enumerate(SERVICES):
        facts[name] = {"port": str(ports[index]), "team": rng.choice(TEAMS), "region": rng.choice(REGIONS)}
        for field, text in (
            ("port", f"The {name} service listens on port {facts[name]['port']}."),
            ("team", f"The {name} service is owned by team {facts[name]['team']}."),
            ("region", f"The {name} service is deployed in the {facts[name]['region']} region."),
        ):
            records.append(MemoryRecord(
                f"{name}-{field}", MemoryKind.SEMANTIC, text, "inventory", 0.9,
                MemoryValidation.VERIFIED, float(len(records)), evidence_ids=("inv",),
            ))
    # Newer, unverified and wrong claims about some ports.
    for name, _ in SERVICES[:5]:
        records.append(MemoryRecord(
            f"{name}-rumour", MemoryKind.EPISODIC, f"The {name} service listens on port 1111.",
            "chat log", 0.4, MemoryValidation.PROVISIONAL, 1000.0,
        ))
    rng.shuffle(records)
    return records, facts


def build_questions(facts):
    templates = {
        "port": "Which port does the {} service listen on?",
        "team": "Which team owns the {} service?",
        "region": "In which region is the {} service deployed?",
    }
    paraphrased = {
        "port": "What number do I connect to for {}?",
        "team": "Who looks after {}?",
        "region": "Where on the map does {} run?",
    }
    fields = ("port", "team", "region")
    direct = [
        ("direct", templates[fields[i % 3]].format(name), facts[name][fields[i % 3]])
        for i, (name, _) in enumerate(SERVICES)
    ]
    indirect = [
        ("paraphrase", paraphrased[fields[i % 3]].format(alias), facts[name][fields[i % 3]])
        for i, (name, alias) in enumerate(SERVICES[:10])
    ]
    return direct + indirect


class Answerer:
    def __init__(self, base_url, model, num_ctx):
        self.base_url, self.model, self.num_ctx = base_url, model, num_ctx
        self.answer, self.prompt_chars = "", 0

    async def propose(self, context):
        notes = "\n".join(
            f"- ({record.validation.value}) {record.content}" for record in context.state.memory
        )
        prompt = (
            f"Memory:\n{notes or '(none)'}\n\nPrefer verified entries.\n"
            f"Question: {context.task}\n"
            'Reply with JSON only: {"answer": "<just the answer>"}'
        )
        parsed, _ = await asyncio.to_thread(generate, self.base_url, self.model, prompt, self.num_ctx, 60)
        self.answer, self.prompt_chars = str(parsed.get("answer", "")), len(prompt)
        return CognitiveProposal()


async def retrieval_probe(base_url, model, num_ctx, seed, limit, embed=None) -> list[dict]:
    records, facts = build_memory(seed)
    questions = build_questions(facts)[:limit]
    choices = [
        ("all_memory", records, None),
        ("retrieved", records, MemoryRetriever()),
        ("default", records, MemoryRetriever(fallback=True)),
        ("no_memory", [], None),
    ]
    if embed is not None:
        choices.insert(3, ("embedded", records, MemoryRetriever(embed=embed)))
    arms = []
    for arm, memory, retriever in choices:
        adapter = Answerer(base_url, model, num_ctx)
        runtime = UnifiedCognitiveRuntime(
            adapter, retriever=retriever,
            initial_state=CognitiveRuntimeState(memory=tuple(memory)), max_observations=1,
        )
        rows = []
        for kind, question, expected in questions:
            started = time.perf_counter()
            step = await runtime.step(question)
            # Was the record holding the answer among those shown?
            shown = [r for r in memory if retriever is None or r.record_id in step.retrieved_memory_ids]
            found = any(re.search(rf"\b{re.escape(expected)}\b", r.content) for r in shown)
            rows.append({
                "found": found,
                "kind": kind, "question": question, "expected": expected, "answer": adapter.answer,
                "correct": bool(re.search(rf"\b{re.escape(expected)}\b", adapter.answer.casefold())),
                "prompt_chars": adapter.prompt_chars, "seconds": time.perf_counter() - started,
            })
        summary = {"arm": arm, "seconds": sum(r["seconds"] for r in rows),
                   "mean_prompt_chars": sum(r["prompt_chars"] for r in rows) / len(rows)}
        for kind in ("direct", "paraphrase"):
            chosen = [r for r in rows if r["kind"] == kind]
            summary[kind] = f"{sum(r['correct'] for r in chosen)}/{len(chosen)}"
            summary[f"{kind}_found"] = f"{sum(r['found'] for r in chosen)}/{len(chosen)}"
        print(model, json.dumps(summary), flush=True)
        arms.append({**summary, "rows": rows})
    return arms


class Chooser:
    def __init__(self, base_url, model, num_ctx):
        self.base_url, self.model, self.num_ctx = base_url, model, num_ctx
        self.answer = ""

    async def propose(self, context):
        goals = "\n".join(
            f"- id {goal['id']}: {goal['goal']} (priority {goal['priority']})" for goal in context.state.goals
        )
        prompt = (
            f"Your goals:\n{goals}\n\nWork on the goal with the highest priority number.\n"
            'Reply with JSON only: {"id": "<that goal\'s id>"}'
        )
        parsed, _ = await asyncio.to_thread(generate, self.base_url, self.model, prompt, self.num_ctx, 40)
        self.answer = str(parsed.get("id", "")).replace("id", "").strip()
        return CognitiveProposal()


async def selection_probe(base_url, model, num_ctx, trials) -> list[dict]:
    arms = []
    for arm, focus in (("all_goals", None), ("focused", CognitiveFocus())):
        rng = random.Random(5)
        rows = []
        for _ in range(trials):
            priorities = rng.sample(range(1, 100), 30)
            goals = tuple(
                {"id": f"g{index}", "goal": f"check the {SERVICES[index % 20][0]} service, item {index}",
                 "priority": value / 100}
                for index, value in enumerate(priorities)
            )
            adapter = Chooser(base_url, model, num_ctx)
            runtime = UnifiedCognitiveRuntime(
                adapter, focus=focus, initial_state=CognitiveRuntimeState(goals=goals),
            )
            started = time.perf_counter()
            await runtime.step("pick a goal")
            expected = max(goals, key=lambda goal: goal["priority"])["id"]
            rows.append({"expected": expected, "answer": adapter.answer,
                         "correct": adapter.answer == expected, "seconds": time.perf_counter() - started})
        summary = {"arm": arm, "correct": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
                   "seconds": sum(r["seconds"] for r in rows)}
        print(model, json.dumps(summary), flush=True)
        arms.append({**summary, "rows": rows})
    return arms


EVENTS = [
    "The checkout service is returning errors to customers.",
    "Error rate on checkout is now 12 percent.",
    "Checkout logs show database connection timeouts.",
    "A customer reports a failed payment at checkout.",
    "Database connection pool is at its limit.",
    "Checkout errors are still occurring.",
    "A deploy to checkout happened an hour ago.",
    "Error rate on checkout is now 15 percent.",
]


class GoalWriter:
    def __init__(self, base_url, model, num_ctx, *, ids, guided=False):
        self.guided = guided
        self.base_url, self.model, self.num_ctx, self.ids = base_url, model, num_ctx, ids
        self.emitted: list[list] = []

    async def propose(self, context):
        current = "\n".join(
            f"- {'id ' + str(goal.get('id')) + ': ' if self.ids else ''}{goal.get('goal')}"
            for goal in context.state.goals
        )
        shape = '{"id": "<short id>", ' if self.ids else "{"
        reuse = (
            "If a goal is already listed, repeat it with the SAME id and do not invent a new one."
            if self.ids else "If a goal is already listed, repeat it with exactly the same wording."
        )
        if self.guided:
            reuse += (
                " A goal is something you will do to fix the problem: start it with a verb such as "
                "check, restart, roll back or raise, name the part it acts on, and never restate the event."
            )
        prompt = (
            f"Event: {context.observations[-1]}\nCurrent goals:\n{current or '(none)'}\n\n"
            f"State your goals now, at most 2. {reuse}\n"
            f'Reply with JSON only: {{"goals": [{shape}"goal": "<goal>", "priority": <0 to 1>}}]}}'
        )
        parsed, _ = await asyncio.to_thread(generate, self.base_url, self.model, prompt, self.num_ctx)
        updates = []
        items = parsed.get("goals")
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and str(item.get("goal", "")).strip():
                update = {"goal": str(item["goal"]), "priority": unit(item.get("priority"))}
                if self.ids and item.get("id") is not None:
                    update["id"] = str(item["id"])
                updates.append(update)
        self.emitted.append(updates)
        return CognitiveProposal(goal_updates=tuple(updates))


async def duplication_probe(base_url, model, num_ctx) -> list[dict]:
    arms = []
    for arm, ids, guided in (
        ("match_by_text", False, False), ("match_by_id", True, False), ("guided", False, True),
    ):
        adapter = GoalWriter(base_url, model, num_ctx, ids=ids, guided=guided)
        runtime = UnifiedCognitiveRuntime(adapter, focus=CognitiveFocus(), max_observations=1)
        for event in EVENTS:
            await runtime.step("handle the incident", observations=(event,))
        seen = {event.casefold().rstrip(".") for event in EVENTS}
        emitted = [goal["goal"] for batch in adapter.emitted for goal in batch]
        summary = {"arm": arm, "goals_emitted": sum(map(len, adapter.emitted)),
                   "copied_events": sum(goal.casefold().rstrip(".") in seen for goal in emitted),
                   "goals_retained": len(runtime.state.goals)}
        print(model, json.dumps(summary), flush=True)
        arms.append({**summary, "retained": list(runtime.state.goals), "emitted": adapter.emitted})
    return arms


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--models", nargs="+", default=["qwen2.5:0.5b", "qwen2.5:3b"])
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--questions", type=int, default=30)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--embed", action="store_true", help=f"add an arm using {DEFAULT_MODEL}")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    embed = TransformersEmbedder() if args.embed else None
    results = {}
    for model in args.models:
        prepare_model(args.base_url, model, args.num_ctx)
        results[model] = {
            "retrieval": await retrieval_probe(
                args.base_url, model, args.num_ctx, args.seed, args.questions, embed,
            ),
        }
        if not args.retrieval_only:
            results[model]["selection"] = await selection_probe(args.base_url, model, args.num_ctx, args.trials)
            results[model]["duplication"] = await duplication_probe(args.base_url, model, args.num_ctx)
        with open(args.out, "w") as handle:
            json.dump({"config": vars(args), "results": results}, handle, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
