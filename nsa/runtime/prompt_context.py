"""One way to put what the runtime knows into a text model's prompt.

``render_context`` turns a ``CognitiveContext`` into text for any backend. The
runtime has already chosen the memories and the goal; this shows them, leaves
out empty parts, and can hold the whole prompt under a token limit. Everything
the runtime shows a model may appear in it, so do not send it to a service that
may not see that data.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping
from itertools import zip_longest

from nsa.cognition.model import CognitiveContext
from nsa.runtime.past_events import describe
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
# For prompts that also list events, where "the note" is read as the whole list. On
# notes alone it does worse than COPIED_ANSWER.
# Without its first sentence, a model shown "was set to 61" may not take 61 as the
# value now.
COPIED_LINE = "What was seen last still holds unless a later line changes it. " + COPIED_ANSWER.replace("copy the note that", "copy the one line above that").replace(
    "<copied note, or none>", "<that one line, or none>")
REJECTED = "Your earlier answer was rejected: nothing observed supports it."
CHANGED = "The recent pattern changed. Check it against the evidence again."


def _entry(text: str) -> str:
    # Later lines are indented, so observed text cannot pose as a section of the prompt.
    return "- " + "\n  ".join(text.strip().splitlines())


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _readings(texts: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Group texts, given oldest first, that differ in one number only.

    Such lines are one reading over time. Returns the newest text of each group
    with the (value, text) of the older ones.
    """
    shapes: dict[tuple[str, ...], list[tuple[str, list[str]]]] = {}
    for text in texts:
        shapes.setdefault(tuple(_NUMBER.split(text)), []).append((text, _NUMBER.findall(text)))
    found = {}
    for same in shapes.values():
        differing = [i for i, column in enumerate(zip(*(numbers for _, numbers in same))) if len(set(column)) > 1]
        if len(differing) == 1:
            found[same[-1][0]] = [(numbers[differing[0]], text) for text, numbers in same[:-1]]
    return found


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
    so refer to them that way in ``instructions``. Repeated observations are shown
    once, at the last time, with how often they occurred. Observations that differ in
    one number only are shown as the newest, with the earlier values.

    With ``max_tokens`` and ``count_tokens`` the returned text never exceeds the
    limit. Memories and matching past events (best match first) and observations (newest first) take turns
    filling it. One that does not fit is left out whole. If even the task and
    instructions do not fit, this raises ``ValueError``.
    """
    if (max_tokens is None) != (count_tokens is None):
        raise ValueError("max_tokens and count_tokens go together")
    past = context.state.past_events
    known = {record.content.strip() for record in context.state.memory}
    times = Counter({event.text: event.count for event in past})
    rejected = False
    newest: dict[str, None] = {}
    for item in reversed(context.observations):
        if isinstance(item, Mapping) and item.get("kind") == "rejected_answer":
            rejected = True
            continue
        text = describe(item)
        if text and text not in known:
            newest.setdefault(text)
            times[text] += 1
    observed = list(newest)
    when = {event.text: event.last for event in past if event.text not in known}
    memories = _noted(context.state.memory) + [text for text in when if text not in newest]

    def often(text: str, shown: str) -> str:
        return f"{shown} ({times[text]} times)" if times[text] > 1 else shown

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
        earlier = sorted((text for text in shown_memories if text in when), key=when.__getitem__)
        readings = _readings(earlier + shown_observed[::-1])
        older = {text for group in readings.values() for _, text in group}

        def events(texts: list[str]) -> str:
            lines = []
            for text in texts:
                if text not in older:
                    before = ", ".join(often(old, value) for value, old in readings.get(text, ()))
                    lines.append(_entry(often(text, text) + (f" (latest; before that, oldest first: {before})" if before else "")))
            return "\n".join(lines)

        shown_notes = [text for text in shown_memories if text not in when]
        past_events, recent_events = events(earlier), events(shown_observed[::-1])
        if shown_notes:
            advice = "Prefer verified notes.\n" if any(m.startswith("(unverified) ") for m in shown_notes) else ""
            parts.append(f"Notes:\n{advice}" + "\n".join(map(_entry, shown_notes)))
        if past_events:
            parts.append(f"Some earlier events, oldest first:\n{past_events}")
        if recent_events:
            parts.append(f"Observed so far, oldest first:\n{recent_events}")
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


__all__ = ["COPIED_ANSWER", "COPIED_LINE", "render_context"]
