"""Runtime-owned retrieval of the memories relevant to one cognitive cycle.

This is a lexical baseline: it matches words, not meaning. It decides what the
model is shown and never changes a record's validation status.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from nsa.runtime.state_contracts import MemoryRecord, MemoryValidation

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or "
    "should that the this to was we what when where which who why will with you".split()
)


def terms(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold())) - _STOPWORDS


def observation_text(observation: Any) -> str:
    """Text carried by an observation: a string, or a mapping's ``text`` value."""
    if isinstance(observation, Mapping):
        observation = observation.get("text")
    return observation if isinstance(observation, str) else ""


@dataclass(frozen=True, slots=True)
class MemoryRetriever:
    """Choose at most ``max_records`` memories that share words with the query.

    Nothing is retrieved when no record reaches ``min_shared_terms``. Rejected
    and expired records are never returned. Records are ranked by shared words,
    then verification, confidence and recency.
    """

    max_records: int = 5
    min_shared_terms: int = 1

    def __post_init__(self) -> None:
        if self.max_records < 1 or self.min_shared_terms < 1:
            raise ValueError("retrieval limits must be >= 1")

    def retrieve(
        self, memory: Sequence[MemoryRecord], query: Sequence[str], now: float
    ) -> tuple[MemoryRecord, ...]:
        wanted = terms(" ".join(query))
        ranked = []
        for record in memory:
            if record.validation is MemoryValidation.REJECTED:
                continue
            if record.expires_at is not None and record.expires_at < now:
                continue
            shared = len(wanted & terms(record.content))
            if shared >= self.min_shared_terms:
                verified = record.validation is MemoryValidation.VERIFIED
                ranked.append(((shared, verified, record.confidence, record.created_at), record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return tuple(record for _, record in ranked[: self.max_records])


__all__ = ["MemoryRetriever", "observation_text", "terms"]
