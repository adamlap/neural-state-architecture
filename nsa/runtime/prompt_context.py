"""One way to put what the runtime knows into a text model's prompt.

``render_context`` turns a ``CognitiveContext`` into text for any backend. The
runtime has already chosen the memories and the goal; this shows them, leaves
out empty parts, and can hold the whole prompt under a token limit. Everything
the runtime shows a model may appear in it, so do not send it to a service that
may not see that data.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from itertools import zip_longest
from typing import Any

from nsa.cognition.model import CognitiveContext
from nsa.runtime.retrieval import observation_text
from nsa.runtime.state_contracts import MemoryRecord, MemoryValidation

# Reply instructions for answers that are copied from notes, not worked out. The
# model names its source and judges it before answering. See docs/DEFAULTS.md.
COPIED_ANSWER = (
    "First copy the note that is about what the question asks, even if it uses other words. "
    "Say whether it really gives what the question asks for. Then answer from it with one number "
    'or one name, or "not stated" if it does not. '
    "Also give your confidence that the answer is right, from 0 to 100.\n"
    'Reply with JSON only: {"note": "<copied note, or none>", "gives_answer": <true or false>, '
    '"answer": "<number or name>", "confidence": <0 to 100>}'
)
REJECTED = "Your earlier answer was rejected: nothing observed supports it."
CHANGED = "The recent pattern changed. Check it against the evidence again."


def _entry(text: str) -> str:
    # Later lines are indented, so observed text cannot pose as a section of the prompt.
    return "- " + "\n  ".join(text.strip().splitlines())


def _observed(item: Any) -> str:
    text = observation_text(item)
    if text or isinstance(item, str):
        return text.strip()
    if isinstance(item, Mapping) and "result" in item:
        asked = item.get("query") or item.get("question")
        result = item["result"]
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return f"{asked}: {result}" if asked else result.strip()
    return json.dumps(item, ensure_ascii=False, default=str)


def _noted(records: tuple[MemoryRecord, ...]) -> list[str]:
    """Memory texts, with their status only where it tells them apart."""
    mixed = len({record.validation is MemoryValidation.VERIFIED for record in records}) > 1
    texts = []
    for record in records:
        status = "verified" if record.validation is MemoryValidation.VERIFIED else "unverified"
        texts.append(f"({status}) {record.content.strip()}" if mixed else record.content.strip())
    return list(dict.fromkeys(texts))


def render_context(
    context: CognitiveContext, instructions: str = "", *,
    max_tokens: int | None = None, count_tokens: Callable[[str], int] | None = None,
) -> str:
    """Memory, observations, goal and task, then ``instructions`` for the reply.

    Memory is headed "Notes" and a task that ends in a question mark "Question",
    so refer to them that way in ``instructions``.

    With ``max_tokens`` and ``count_tokens`` the returned text never exceeds the
    limit. Memories (best match first) and observations (newest first) take turns
    filling it. One that does not fit is left out whole. If even the task and
    instructions do not fit, this raises ``ValueError``.
    """
    if (max_tokens is None) != (count_tokens is None):
        raise ValueError("max_tokens and count_tokens go together")
    memories = _noted(context.state.memory)
    known = {record.content.strip() for record in context.state.memory}
    rejected = False
    newest: dict[str, None] = {}
    for item in reversed(context.observations):
        if isinstance(item, Mapping) and item.get("kind") == "rejected_answer":
            rejected = True
            continue
        text = _observed(item)
        if text and text not in known:
            newest.setdefault(text)
    observed = list(newest)

    closing = []
    goal = (context.metadata.get("current_goal") or {}).get("goal")
    if goal and str(goal).strip() != context.task.strip():
        closing.append(f"Current goal: {goal}")
    if (context.metadata.get("anticipation") or {}).get("anomalous"):
        closing.append(CHANGED)
    if rejected:
        closing.append(REJECTED)
    closing.append(f"{'Question' if context.task.rstrip().endswith('?') else 'Task'}: {context.task}")
    if instructions.strip():
        closing.append(instructions.strip())

    def render(shown_memories: list[str], shown_observed: list[str]) -> str:
        parts = [context.system.strip()] if context.system and context.system.strip() else []
        if shown_memories:
            advice = "Prefer verified notes.\n" if any(m.startswith("(unverified) ") for m in shown_memories) else ""
            parts.append(f"Notes:\n{advice}" + "\n".join(map(_entry, shown_memories)))
        if shown_observed:
            parts.append("Observed so far, oldest first:\n" + "\n".join(map(_entry, reversed(shown_observed))))
        return "\n\n".join([*parts, "\n".join(closing)])

    if max_tokens is None or count_tokens is None:
        return render(memories, observed)
    chosen: tuple[list[str], list[str]] = ([], [])
    text = render(*chosen)
    if count_tokens(text) > max_tokens:
        raise ValueError("the task and instructions alone exceed max_tokens")
    for pair in zip_longest(memories, observed):
        for kept, entry in zip(chosen, pair):
            if entry is None:
                continue
            kept.append(entry)
            longer = render(*chosen)
            if count_tokens(longer) <= max_tokens:
                text = longer
            else:
                kept.pop()
    return text


__all__ = ["COPIED_ANSWER", "render_context"]
