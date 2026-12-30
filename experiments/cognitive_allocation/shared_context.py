"""Does the shared ``render_context`` do as well as prompts written for each task?

Both arms go through the real runtime, with the same retrieval and the same reply
instructions; only the way NSA's state is shown differs.

* services: facts about services in 65 records, some asked in other words.
* notes: 55 notes, always asked in other words; a third have no answer there.

Seeds below 100 are for development. Held-out notes are about boats, not offices.

Set before the held-out run (seeds 111 to 113, arms by_hand, shared, shared_check, and
``run_evaluation`` seeds 107 and 108 with and without ``--shared-context``):

* ``shared`` is recommended if it has at least as many right answers as ``by_hand`` over
  all three tasks together, and no single task is worse beyond chance (p < 0.05).
* ``shared_check`` is recommended for copied answers if it has more right answers than
  ``shared`` beyond chance, and loses at most 5% of the questions without an answer.

    uv run --no-sync python -m experiments.cognitive_allocation.shared_context --seeds 1 --out results/<name>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time

from experiments.cognitive_allocation.effort_signals import REPLY as REPLY_FORMAT
from experiments.cognitive_allocation.effort_signals import ask, prompt_for
from experiments.cognitive_allocation.handbook import NOT_STATED
from experiments.cognitive_allocation.run_memory_goals import build_memory, build_questions
from experiments.cognitive_allocation.search_by_meaning import build_cases
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.embedders import TransformersEmbedder
from nsa.runtime.line_check import ask_from_line
from nsa.runtime.prompt_context import render_context
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

REPLY = (f'Answer from the notes with one number or one name, or "{NOT_STATED}" if they do not say. '
         "Also give your confidence that the answer is right, from 0 to 100.\n"
         'Reply with JSON only: {"answer": "<number or name>", "confidence": <0 to 100>}')
OTHER = "The notes may use other words than the question. "
QUOTE = ("First copy the note that is about what the question asks, even if it uses other words. Then answer "
         f'from it with one number or one name, or "{NOT_STATED}" if no note is about that. '
         "Also give your confidence that the answer is right, from 0 to 100.\n"
         'Reply with JSON only: {"note": "<copied note, or none>", "answer": "<number or name>", '
         '"confidence": <0 to 100>}')
QUOTE_FORMAT = {**REPLY_FORMAT, "required": ["note", *REPLY_FORMAT["required"]],
                "properties": {"note": {"type": "string"}, **REPLY_FORMAT["properties"]}}
STRICT = QUOTE.replace("Then answer ", "A note about another subject or another name does not count: "
                       "then write none. Then answer ")
CHECK = (QUOTE.replace("Then answer ", "Say whether it really gives what the question asks for. Then answer ")
         .replace("if no note is about that", "if it does not")
         .replace('"answer": "<number', '"gives_answer": <true or false>, "answer": "<number'))
# "The note" can be read as a whole section when the prompt also lists events.
ONE_LINE = "What was seen last still holds unless a later line changes it. " + CHECK.replace("copy the note that", "copy the one line above that").replace("<copied note, or none>", "<that one line, or none>")
CHECK_FORMAT = {**QUOTE_FORMAT, "required": ["note", "gives_answer", *REPLY_FORMAT["required"]],
                "properties": {"note": {"type": "string"}, "gives_answer": {"type": "boolean"},
                               **REPLY_FORMAT["properties"]}}


def by_hand(context) -> str:
    return prompt_for({"lines": [r.content for r in context.state.memory], "question": context.task})


ARMS = {
    "by_hand": by_hand,
    "shared": lambda context: render_context(context, REPLY),
    "shared_other": lambda context: render_context(context, OTHER + REPLY),
    "shared_plain": lambda context: render_context(context, REPLY).replace("\n- ", "\n"),
    "shared_quote": lambda context: render_context(context, QUOTE),
    "shared_strict": lambda context: render_context(context, STRICT),
    "shared_check": lambda context: render_context(context, CHECK),
    "shared_line": lambda context: render_context(context, ONE_LINE),
    "checked": None,  # ask_from_line with CHECK, up to two calls
}


class Model:
    def __init__(self, args, show) -> None:
        self.args, self.show, self.reply, self.prompt = args, show, {}, ""

    async def propose(self, context):
        if self.show is None:
            await ask_from_line(context, self.ask, CHECK)
        else:
            await self.ask(self.show(context))
        return CognitiveProposal()

    async def ask(self, prompt):
        self.prompt = prompt
        self.reply = await asyncio.to_thread(
            ask, self.args.base_url, self.args.model, self.prompt,
            **({"reply_format": CHECK_FORMAT if "gives_answer" in self.prompt else QUOTE_FORMAT,
                "num_predict": 100} if '{"note"' in self.prompt else {}),
        )
        return self.reply["text"]


def cases_for(seed: int, count: int, only: str | None):
    records, facts = build_memory(seed)
    for number, (kind, question, expected) in enumerate(build_questions(facts)[:count] if only != "notes" else ()):
        yield {"id": f"services-{seed}-{number}", "kind": kind, "question": question, "expected": expected}, records
    for case in build_cases(seed, count, same_words=False) if only != "services" else ():
        notes = case.pop("notes")
        yield {**case, "id": "notes-" + case["id"]}, [MemoryRecord(
            str(i), MemoryKind.SEMANTIC, text, "notes", 1.0, MemoryValidation.PROVISIONAL, float(i),
        ) for i, text in enumerate(notes)]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=["by_hand", "shared"])
    parser.add_argument("--only", choices=["services", "notes"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error("--out exists")
    search = MemoryRetriever(max_records=3, embed=TransformersEmbedder(), fallback=True)
    rows = []
    for seed in args.seeds:
        for case, records in cases_for(seed, args.count, args.only):
            case["answers"] = {}
            for arm in args.arms:
                model = Model(args, ARMS[arm])
                runtime = UnifiedCognitiveRuntime(
                    model, retriever=search, max_memory=len(records), clock=lambda: 2000.0,
                    initial_state=CognitiveRuntimeState(memory=tuple(records)),
                )
                started = time.perf_counter()
                await runtime.step(case["question"])
                answer = model.reply["answer"]
                expected = rf"\b{re.escape(case['expected'])}\b"
                case["answers"][arm] = {
                    "answer": answer, "text": model.reply["text"], "prompt": model.prompt,
                    "right": bool(re.search(expected, answer)),
                    "seconds": time.perf_counter() - started,
                }
            rows.append(case)
            with open(args.out, "w") as handle:  # keep what is done if this is stopped
                json.dump({"config": vars(args), "rows": rows}, handle, indent=1)
    for kind in dict.fromkeys(r["kind"] for r in rows):
        some = [r for r in rows if r["kind"] == kind]
        print(kind, len(some), {arm: sum(r["answers"][arm]["right"] for r in some) for arm in args.arms})


if __name__ == "__main__":
    asyncio.run(main())
