"""Check that an answer stands in the line closest to the question, and ask again if not.

    async def propose(self, context):
        reply = await ask_from_line(context, self.generate, max_tokens=..., count_tokens=...)

A model can answer from a line about the right thing that does not answer the question,
such as a fault of the crane when asked for its level, or say "not stated" with the
answer in front of it. Words are compared, no model judges. For answers copied from
what was observed, not for ones that are worked out.
"""
from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from nsa.runtime.grounding import _contains, _tokens
from nsa.runtime.prompt_context import COPIED_LINE, render_context
from nsa.runtime.retrieval import terms

_ADDED = re.compile(r"(?: \(\d+ times\))?(?: \(latest; before that, oldest first: .*\))?$")  # by render_context
_ENTRY = re.compile(r"^- .*(?:\n  .*)*", re.MULTILINE)
MAX_LINES = 8


@dataclass(frozen=True, slots=True)
class LineReply:
    """The reply to use, the first one, and the lines asked about again, if any."""

    reply: dict[str, Any]
    first: dict[str, Any]
    lines: tuple[str, ...] = ()


def _parse(text: Any) -> dict[str, Any]:
    if isinstance(text, dict):
        return text
    found = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        reply = json.loads(found.group()) if found else {}
    except ValueError:
        reply = {}
    return reply if isinstance(reply, dict) else {}


def shown_lines(prompt: str, task: str) -> list[str]:
    """The entries ``render_context`` listed, each with its indented further lines."""
    return [entry[2:] for entry in _ENTRY.findall(prompt[:prompt.rfind(f": {task}")])]


def _single_events(prompt: str, task: str) -> frozenset[str]:
    """Events listed without a count: they happened once."""
    start = min((at for heading in ("Some earlier events, ", "Observed so far, ")
                 if (at := prompt.find(heading)) >= 0), default=len(prompt))
    return frozenset(line for line in shown_lines(prompt[start:], task) if _ADDED.search(line).group() == "")


def lines_to_reread(lines: list[str], copied: str, answer: str, task: str) -> tuple[str, ...]:
    """The lines to ask about again, or none if the answer stands in one of the closest.

    The closest lines share the most words with the task. The line the model copied is
    added if it was really shown, because the closest line can still be the wrong one.
    """
    asked = terms(task)
    shared = {line: len(asked & terms(_ADDED.sub("", line))) for line in lines}
    best = max(shared.values(), default=0)
    if not best:
        return ()
    closest = [line for line, count in shared.items() if count == best][-MAX_LINES:]
    phrase = _tokens(answer)
    if phrase and any(_contains(_tokens(line), phrase) for line in closest):
        return ()
    copied = copied.strip().removeprefix("- ")
    return tuple(line for line in shared
                 if line in closest or copied and copied.startswith(_ADDED.sub("", line)))


def _with_closest(prompt: str, closest: tuple[str, ...], task: str) -> str:
    at = prompt.rfind("\n", 0, prompt.rfind(f": {task}")) + 1
    gap = "" if prompt[:at].endswith("\n\n") else "\n"
    return f"{prompt[:at]}{gap}Lines closest to the question:\n{_listed(closest)}\n\n{prompt[at:]}"


def _listed(lines: tuple[str, ...], once: frozenset[str] = frozenset()) -> str:
    return "\n".join(f"- {line} (1 time)" if line in once else f"- {line}" for line in lines)


async def ask_from_line(
    context: Any, ask: Callable[[str], Any | Awaitable[Any]], instructions: str = COPIED_LINE, *,
    again: bool = True, max_tokens: int | None = None, count_tokens: Callable[[str], int] | None = None,
) -> LineReply:
    """Ask with ``render_context``, check the answer, and ask once more if needed.

    ``ask`` takes a prompt and returns the reply, as JSON text or a mapping with the
    copied line as ``note`` and the ``answer``. The first prompt repeats the closest
    lines before the question; the second holds only those. Both stay within
    ``max_tokens``, as counted by ``count_tokens``. ``again=False`` saves the second call.
    """
    async def reply_to(prompt: str) -> dict[str, Any]:
        reply = ask(prompt)
        return _parse(await reply if inspect.isawaitable(reply) else reply)

    def fits(prompt: str) -> bool:
        return max_tokens is None or count_tokens is None or count_tokens(prompt) <= max_tokens

    task = context.task or ""
    prompt = plain = render_context(context, instructions, max_tokens=max_tokens, count_tokens=count_tokens)
    shown = shown_lines(plain, task)
    if closest := lines_to_reread(shown, "", "", task):
        prompt = _with_closest(plain, closest, task)
        if not fits(prompt):  # make room by showing fewer of the other lines
            room = max_tokens - count_tokens(f"Lines closest to the question:\n{_listed(closest)}\n\n")
            try:
                prompt = _with_closest(
                    render_context(context, instructions, max_tokens=room, count_tokens=count_tokens), closest, task)
            except ValueError:
                prompt = plain
            prompt = prompt if fits(prompt) else plain
    first = await reply_to(prompt)
    lines = lines_to_reread(shown, str(first.get("note") or ""), str(first.get("answer") or ""), task)
    # The count is added because "how often" cannot be answered from a line without one.
    label = "Question" if task.rstrip().endswith("?") else "Task"
    second = f"Notes:\n{_listed(lines, _single_events(plain, task))}\n\n{label}: {task}\n{instructions}"
    if not again or not lines or not fits(second):
        return LineReply(first, first)
    return LineReply(await reply_to(second), first, lines)


__all__ = ["LineReply", "ask_from_line", "lines_to_reread"]
