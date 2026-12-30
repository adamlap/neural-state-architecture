"""Observations that left the recent window, kept word for word.

Identical ones become a single entry with a count, so a log that repeats itself
stays small. No model writes here: what is kept is exactly what was observed.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from nsa.runtime.retrieval import MemoryRetriever, observation_text
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation

MAX_CHARS = 1000  # longer observations, such as whole documents, are not kept
MAX_SHOWN = 8


@dataclass(frozen=True, slots=True)
class PastEvent:
    """One observed text, where in the order it came first and last, and how often."""

    text: str
    first: int
    last: int
    count: int = 1

    def __post_init__(self) -> None:
        if not self.text or not 0 <= self.first <= self.last or not 1 <= self.count <= self.last - self.first + 1:
            raise ValueError("invalid past event")

    def __deepcopy__(self, memo: dict) -> PastEvent:
        return self  # immutable, and there may be thousands


def describe(observation: Any) -> str:
    """The text of an observation: its own text, a tool result, or JSON."""
    text = observation_text(observation)
    if text or isinstance(observation, str):
        return text.strip()
    if isinstance(observation, Mapping) and "result" in observation:
        asked = observation.get("query") or observation.get("question")
        result = observation["result"]
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return f"{asked}: {result}" if asked else result.strip()
    return json.dumps(observation, ensure_ascii=False, default=str)


def remember(events: tuple[PastEvent, ...], leaving: Iterable[Any], limit: int) -> tuple[PastEvent, ...]:
    """Add observations, oldest first. Events stay ordered by when they last occurred."""
    texts = [
        text for item in leaving
        if not (isinstance(item, Mapping) and item.get("kind") == "rejected_answer")
        and (text := describe(item)) and len(text) <= MAX_CHARS
    ]
    if not texts or not limit:
        return events
    kept = {event.text: event for event in events}
    position = events[-1].last + 1 if events else 0
    for position, text in enumerate(texts, position):
        before = kept.pop(text, None)
        kept[text] = (PastEvent(text, position, position) if before is None
                      else replace(before, last=position, count=before.count + 1))
    return tuple(kept.values())[-limit:]


def relevant(events: tuple[PastEvent, ...], search: MemoryRetriever, query: list[str]) -> tuple[PastEvent, ...]:
    """The events matching the query, best first. Nothing when none match."""
    records = [MemoryRecord(str(index), MemoryKind.EPISODIC, event.text, "observation", 1.0,
                            MemoryValidation.PROVISIONAL, float(event.last))
               for index, event in enumerate(events)]
    return tuple(events[int(record.record_id)] for record in search.retrieve(records, query, 0.0))
