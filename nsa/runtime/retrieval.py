"""Runtime-owned retrieval of the memories relevant to one cognitive cycle.

By default this matches words, not meaning. Supply ``embed`` to also match by
similarity; it is any ``embed(list_of_texts) -> list_of_vectors`` function, the
same contract as ``nsa.cognition.conditions``, so no model server is required.
Retrieval decides what the model is shown and never changes a record's
validation status.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Any, Callable, Mapping, Sequence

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


Embed = Callable[[list[str]], Sequence[Sequence[float]]]


def _unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(isfinite(value) for value in vector):
        raise ValueError("embeddings must be non-empty and finite")
    norm = sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector) if norm else vector


@dataclass(frozen=True, slots=True)
class MemoryRetriever:
    """Choose at most ``max_records`` memories relevant to the query.

    A record qualifies by sharing ``min_shared_terms`` words with the query or,
    with ``embed``, by reaching ``min_similarity`` cosine similarity to it.
    Records are ranked by shared words (plus similarity when embedding), then
    verification, confidence and recency. Rejected and expired records are never
    returned. A good ``min_similarity`` depends on the embedding model.

    With ``by_meaning`` (needs ``embed``), similarity alone decides the order and
    shared words no longer outweigh it, which matters once long records share
    everyday words with any query. When there is room for more than one record,
    the last place goes to the best match on rare words, so an exact name or code
    the embedding model does not know is still found.

    With ``linked``, records naming a rare query word come first, followed by
    records that share another rare word with them (one hop).

    With ``fallback``, return the last ``max_records`` eligible records when
    neither a distinctive term nor a close embedding matches.

    Set ``max_content_tokens`` and ``count_tokens`` together to budget the
    sum of individual record contents. Prompt framing is not included.
    Skip oversized records without truncation or changes to stored evidence.
    """

    max_records: int = 5
    min_shared_terms: int = 1
    embed: Embed | None = None
    min_similarity: float = 0.3
    by_meaning: bool = False
    linked: bool = False
    fallback: bool = False
    max_content_tokens: int | None = None
    count_tokens: Callable[[str], int] | None = None
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_content_tokens is None:
            if self.count_tokens is not None:
                raise ValueError("count_tokens requires max_content_tokens")
        elif type(self.max_content_tokens) is not int or self.max_content_tokens < 0:
            raise ValueError("max_content_tokens must be a nonnegative integer")
        elif not callable(self.count_tokens):
            raise ValueError("max_content_tokens requires count_tokens")
        if self.by_meaning and (self.embed is None or self.linked):
            raise ValueError("by_meaning requires embed and cannot be combined with linked")
        if self.max_records < 1 or self.min_shared_terms < 1:
            raise ValueError("retrieval limits must be >= 1")
        if not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be in [-1, 1]")

    def _similarities(self, text: str, contents: Sequence[str]) -> list[float]:
        """Cosine similarity of each content to ``text``, embedding each content once."""
        wanted = list(dict.fromkeys(contents))
        missing = [content for content in wanted if content not in self._cache]
        vectors = list(self.embed([text, *missing]))
        if len(vectors) != len(missing) + 1:
            raise ValueError("embed must return one vector per text")
        query, *fresh = (_unit_vector(vector) for vector in vectors)
        cache = {content: self._cache[content] for content in wanted if content in self._cache}
        cache.update(zip(missing, fresh))
        # Keep only what is still in memory, so the cache stays bounded.
        self._cache.clear()
        self._cache.update(cache)
        if any(len(cache[content]) != len(query) for content in wanted):
            raise ValueError("embeddings must share one dimension")
        return [sum(a * b for a, b in zip(query, cache[content])) for content in contents]

    def retrieve(
        self, memory: Sequence[MemoryRecord], query: Sequence[str], now: float
    ) -> tuple[MemoryRecord, ...]:
        text = " ".join(part for part in query if part)
        wanted = terms(text)
        usable = [
            record for record in memory
            if record.validation is not MemoryValidation.REJECTED
            and (record.expires_at is None or record.expires_at >= now)
        ]
        similarities = None
        if self.embed is not None and usable:
            similarities = self._similarities(text, [record.content for record in usable])
        words = [terms(record.content) for record in usable]
        close = similarities is not None and any(value >= self.min_similarity for value in similarities)
        if self.by_meaning and similarities is not None and (close or not self.fallback):
            return self._fit(self._rank_by_meaning(usable, similarities, words, wanted))
        frequencies = self._rare_words(words) if self.linked or (self.fallback and not close) else None
        if self.fallback and not close and frequencies is not None and not (frequencies[1] & wanted):
            return self._fit(usable, newest_first=True)
        ranked = []
        for index, record in enumerate(usable):
            shared = len(wanted & words[index])
            score = float(shared)
            relevant = shared >= self.min_shared_terms
            if similarities is not None:
                score += similarities[index]
                relevant = relevant or similarities[index] >= self.min_similarity
            if relevant:
                verified = record.validation is MemoryValidation.VERIFIED
                ranked.append(((score, verified, record.confidence, record.created_at), record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        found = [record for _, record in ranked]
        if self.linked and frequencies is not None:
            found = self._follow_links(usable, found, wanted, words, *frequencies)
        return self._fit(found)

    def _rank_by_meaning(
        self, usable: list[MemoryRecord], similarities: Sequence[float],
        words: Sequence[frozenset[str]], wanted: frozenset[str],
    ) -> list[MemoryRecord]:
        def tie_break(index: int) -> tuple:
            record = usable[index]
            return record.validation is MemoryValidation.VERIFIED, record.confidence, record.created_at

        order = sorted(
            (index for index, value in enumerate(similarities) if value >= self.min_similarity),
            key=lambda index: (similarities[index], *tie_break(index)), reverse=True,
        )
        counts, rare = self._rare_words(words)
        named = {
            index: sum(1 / counts[word] for word in shared)
            for index, record_words in enumerate(words)
            if len(shared := record_words & wanted & rare) >= self.min_shared_terms
        }
        if named:
            best = max(named, key=lambda index: (named[index], similarities[index], *tie_break(index)))
            place = self.max_records - 1
            if best not in order[:self.max_records] and (place or not order):
                order = [index for index in order if index != best]
                order.insert(place, best)
        return [usable[index] for index in order]

    def _fit(self, records: list[MemoryRecord], *, newest_first: bool = False) -> tuple[MemoryRecord, ...]:
        remaining = self.max_content_tokens
        if remaining is None or self.count_tokens is None:
            return tuple(records[-self.max_records:] if newest_first else records[:self.max_records])
        selected = []
        for record in reversed(records) if newest_first else records:
            if not remaining or len(selected) == self.max_records:
                break
            cost = self.count_tokens(record.content)
            if type(cost) is not int or cost < 0:
                raise ValueError("count_tokens must return a nonnegative integer")
            if cost <= remaining:
                selected.append(record)
                remaining -= cost
        if newest_first:
            selected.reverse()
        return tuple(selected)

    @staticmethod
    def _rare_words(words: Sequence[frozenset[str]]) -> tuple[Counter, frozenset[str]]:
        counts = Counter(word for record_words in words for word in record_words)
        limit = max(2, len(words) // 4)
        return counts, frozenset(word for word, count in counts.items() if count <= limit)

    def _follow_links(
        self, usable: list[MemoryRecord], found: list[MemoryRecord], wanted: frozenset[str],
        words: Sequence[frozenset[str]], counts: Counter, rare: frozenset[str],
    ) -> list[MemoryRecord]:
        by_record = dict(zip(map(id, usable), words))
        seeds = [record for record in found if by_record[id(record)] & wanted & rare]
        bridges = {word for record in seeds for word in by_record[id(record)]} & rare - wanted
        chosen = {id(record) for record in seeds}
        hops = [
            (sum(1 / counts[word] for word in record_words & bridges), record)
            for record, record_words in zip(usable, words)
            if record_words & bridges and id(record) not in chosen
        ]
        hops.sort(key=lambda item: (item[0], item[1].confidence, item[1].created_at), reverse=True)
        ordered = seeds + [record for _, record in hops]
        chosen = {id(record) for record in ordered}
        return ordered + [record for record in found if id(record) not in chosen]


__all__ = ["MemoryRetriever", "observation_text", "terms"]
