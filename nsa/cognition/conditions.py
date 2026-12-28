"""Conditions written as examples, which learn from a teacher and combine with AND / OR / NOT.

A ``SemanticCondition`` answers a yes/no question about a sentence in any language its embedder understands. It keeps
labelled examples, fits a small linear head on their embeddings, and works out from them how far from the
boundary a score must be before it is worth anything (leave-one-out). Below that it abstains. Above it, it still answers alone only once a
``TrustLedger`` says it has agreed with the teacher often enough on live sentences. Otherwise the teacher is asked, and
the answer becomes a new example.

What evolves is the examples, the margin and the trust; the rules you compose from conditions are yours. A verdict is
information: it grants no capability and approves no action.

**The margin is a cheap filter, not a guarantee.** It is worked out from the examples, so it cannot see phrasing unlike
them: in the study (``experiments/semantic_conditions``) a head scored 98% on its own kind of sentence and 66% on
separately written ones. Only comparison with the teacher on live sentences catches that, and it does so after the fact.
Do not use a learned verdict alone where being wrong is costly.

Needs NumPy and an embedder you supply: ``embed(list_of_texts) -> list_of_vectors``.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from nsa.cognition.trust import TrustLedger
from nsa.core.files import replace_file

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]
Teacher = Callable[[str, str], "bool | None"]          # (condition name, text) -> verdict, or None if it cannot tell
_RANK = {"seed": 2, "human": 2, "teacher": 1}          # who may overrule whom


class CachedEmbedder:
    """Unit-length embeddings, each text computed once (least recently used are dropped).

    ``model`` identifies the embedding model: examples and trust do not carry over to another one.
    """

    def __init__(self, embed: Embedder, model: str, max_items: int = 4096) -> None:
        self.embed, self.model, self.max_items = embed, model, max_items
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        fresh = {}
        if missing:
            for text, vector in zip(missing, self.embed(missing)):
                v = np.asarray(vector, dtype=float)
                norm = float(np.linalg.norm(v))
                if not np.isfinite(norm) or norm == 0.0:
                    raise ValueError("embedder returned an empty or non-finite vector")
                fresh[text] = v / norm
        out = [fresh[t] if t in fresh else self._cache[t] for t in texts]
        for t, v in zip(texts, out):
            self._cache[t] = v
            self._cache.move_to_end(t)
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return np.stack(out)


@dataclass(frozen=True)
class Verdict:
    value: bool | None          # None: unknown, do not rely on it
    source: str                 # "learned" | "teacher" | "rule" | "none"
    score: float = 0.0


class Condition:
    """Anything with a three-valued answer; ``&``, ``|`` and ``~`` combine them and skip what cannot change the result."""

    def evaluate(self, text: str, *, trusted: bool = True) -> Verdict:
        raise NotImplementedError

    def __and__(self, other: "Condition") -> "Condition":
        return _Both(self, other, decisive=False)

    def __or__(self, other: "Condition") -> "Condition":
        return _Both(self, other, decisive=True)

    def __invert__(self) -> "Condition":
        return _Not(self)


class Rule(Condition):
    """An exact test written in code (a number differs, the sender is known): never learned, never guessed."""

    def __init__(self, test: Callable[[str], bool | None]) -> None:
        self.test = test

    def evaluate(self, text: str, *, trusted: bool = True) -> Verdict:
        value = self.test(text)
        return Verdict(None if value is None else bool(value), "rule")


class _Not(Condition):
    def __init__(self, inner: Condition) -> None:
        self.inner = inner

    def evaluate(self, text: str, *, trusted: bool = True) -> Verdict:
        v = self.inner.evaluate(text, trusted=trusted)
        return Verdict(None if v.value is None else not v.value, v.source, -v.score)


class _Both(Condition):
    """AND (``decisive=False``) or OR (``decisive=True``): one decisive side settles it, even if the other is unknown."""

    def __init__(self, left: Condition, right: Condition, decisive: bool) -> None:
        self.left, self.right, self.decisive = left, right, decisive

    def evaluate(self, text: str, *, trusted: bool = True) -> Verdict:
        first = self.left.evaluate(text, trusted=trusted)
        if first.value is self.decisive:
            return first
        second = self.right.evaluate(text, trusted=trusted)
        if second.value is self.decisive or first.value is not None:
            return second
        return first


class SemanticCondition(Condition):
    def __init__(self, name: str, embedder: CachedEmbedder, *, ledger: TrustLedger | None = None, teacher: Teacher | None = None,
                 path: str | os.PathLike[str] | None = None, max_examples: int = 400, min_per_class: int = 4,
                 target_accuracy: float = 0.95, ridge: float = 1.0) -> None:
        self.name, self.embedder, self.teacher = name, embedder, teacher
        self.ledger = ledger if ledger is not None else TrustLedger()
        self.path = Path(path) if path else None
        self.max_examples, self.min_per_class = max_examples, max(2, min_per_class)
        self.target_accuracy, self.ridge = target_accuracy, ridge
        self._examples: "OrderedDict[str, tuple[bool, str]]" = OrderedDict()    # text -> (label, source)
        self._head: tuple[np.ndarray, float] | None = None
        self._fitted = False
        if self.path and self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                for text, label, source in saved["examples"]:
                    if source in _RANK:
                        self._examples[str(text)] = (bool(label), source)
            except (OSError, ValueError, KeyError, TypeError):
                self._examples = OrderedDict()

    # ── examples ─────────────────────────────────────────────────────────────
    def add_example(self, text: str, label: bool, source: str = "seed") -> bool:
        """False if refused: a teacher cannot overwrite what a person (or the author's seeds) said about the same text."""
        if source not in _RANK:
            raise ValueError(f"source must be one of {sorted(_RANK)}")
        old = self._examples.get(text)
        if old and _RANK[old[1]] > _RANK[source]:
            return False
        self._examples[text] = (bool(label), source)
        self._examples.move_to_end(text)
        while len(self._examples) > self.max_examples:      # the oldest teacher label goes first; people's last
            victim = next((t for t, (_, s) in self._examples.items() if s == "teacher"), next(iter(self._examples)))
            del self._examples[victim]
        self._fitted = False
        self._save()
        return True

    @property
    def examples(self) -> list[tuple[str, bool, str]]:
        return [(t, label, source) for t, (label, source) in self._examples.items()]

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(self.path.name + ".tmp")
        part.write_text(json.dumps({"examples": self.examples}, ensure_ascii=False), encoding="utf-8")
        replace_file(part, self.path)

    # ── the learned head ─────────────────────────────────────────────────────
    def _fit(self) -> None:
        self._fitted, self._head = True, None
        labels = [label for label, _ in self._examples.values()]
        if min(labels.count(True), labels.count(False)) < self.min_per_class:
            return
        X = self.embedder(list(self._examples))
        A = np.hstack([X, np.ones((len(X), 1))])
        t = np.where(labels, 1.0, -1.0)
        inverse = np.linalg.inv(A @ A.T + self.ridge * np.eye(len(A)))      # dual ridge regression
        alpha = inverse @ t
        # leave-one-out scores in closed form: how each example would be judged by a head that never saw it
        held_out = t - alpha / np.diag(inverse)
        order = np.argsort(-np.abs(held_out))
        right = np.cumsum(np.sign(held_out[order]) == t[order]) / np.arange(1, len(t) + 1)
        good = [i for i in range(self.min_per_class, len(t)) if right[i] >= self.target_accuracy]
        margin = float(np.abs(held_out[order][good[-1]])) if good else float("inf")
        self._head = (A.T @ alpha, margin)

    def score(self, text: str) -> tuple[float, float]:
        """(score, margin): positive means yes; it means little unless ``abs(score) >= margin``. No head yet: (0, inf)."""
        if not self._fitted:
            self._fit()
        if self._head is None:
            return 0.0, float("inf")
        weights, margin = self._head
        return float(weights[:-1] @ self.embedder([text])[0] + weights[-1]), margin

    # ── deciding ─────────────────────────────────────────────────────────────
    def evaluate(self, text: str, *, trusted: bool = True) -> Verdict:
        """``trusted=False`` (third-party content) may be judged but never teaches anything."""
        score, margin = self.score(text)
        confident = abs(score) >= margin and score != 0.0
        confidence = 1.0 if confident else 0.0          # the ledger counts only answers past the margin
        known = self._examples.get(text)
        if known is not None:
            return Verdict(known[0], "learned", 1.0 if known[0] else -1.0)
        model = self.embedder.model
        if confident and not self.ledger.needs_teacher(self.name, confidence, model=model):
            return Verdict(score > 0, "learned", score)
        truth = self.teacher(self.name, text) if self.teacher else None
        if truth is None:
            if confident and self.ledger.trusted(self.name, model=model):
                return Verdict(score > 0, "learned", score)
            return Verdict(None, "none", score)
        if trusted:
            if confident:
                self.ledger.record(self.name, confidence, _word(score > 0), _word(truth), model=model)
            self.add_example(text, truth, "teacher")
        return Verdict(bool(truth), "teacher", score)

    def correct(self, text: str, label: bool) -> None:
        """A person's verdict: becomes an example, and counts for more against the learned answer."""
        score, margin = self.score(text)
        if abs(score) >= margin and score != 0.0:
            self.ledger.record(self.name, 1.0, _word(score > 0), _word(label), model=self.embedder.model, human=True)
        self.add_example(text, label, "human")


def _word(value: Any) -> str:
    return "yes" if value else "no"


__all__ = ["CachedEmbedder", "Condition", "Rule", "SemanticCondition", "Verdict"]
