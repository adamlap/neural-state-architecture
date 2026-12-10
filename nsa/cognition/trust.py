"""Earned trust for a fast decision path (System 1).

A fast model shadows a slower, stronger one (the teacher) and may answer alone only after the two have agreed often enough
on confident decisions of that kind. While trusted it is still spot-checked, so one that drifts loses the right again.

Trust decides only *who answers a question*. It grants no capability and approves no action. Agreement with a teacher is
not proof of correctness (both can be wrong), which is why verdicts from a person weigh more.
"""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from nsa.cognition.system_one_runtime import DecisionQuestion, SystemOneController
from nsa.core.state import CanonicalState


@dataclass(frozen=True)
class TrustPolicy:
    min_confidence: float = 0.8   # less confident answers are never used alone, nor counted
    min_samples: int = 100        # compared decisions needed before trust can be given
    min_agreement: float = 0.95   # weighted share of them that must match
    window: int = 150             # only the most recent ones count
    spot_check_every: int = 20    # while trusted, one in this many goes to the teacher anyway
    human_weight: float = 5.0     # a person's verdict counts this many times a teacher's

    def __post_init__(self) -> None:
        if not 0 < self.min_samples <= self.window:
            raise ValueError("need 0 < min_samples <= window, or trust could never be earned")
        if self.spot_check_every < 1:
            raise ValueError("spot_check_every must be at least 1: a trusted path is always checked")
        if not 0.0 < self.min_agreement <= 1.0 or not 0.0 <= self.min_confidence <= 1.0 or self.human_weight <= 0:
            raise ValueError("min_agreement, min_confidence or human_weight out of range")


class TrustLedger:
    """Per-decision-kind record of agreement. With ``path`` it survives restarts; an unreadable file means no trust."""

    def __init__(self, policy: TrustPolicy | None = None, path: str | os.PathLike[str] | None = None) -> None:
        self.policy = policy or TrustPolicy()
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._kinds: dict[str, dict[str, Any]] = {}   # name -> {"model": str, "rows": [[agreed, weight], ...]}
        self._served: dict[str, int] = {}
        if self.path and self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self._kinds = {str(name): {"model": str(k["model"]), "rows": [[bool(a), float(w)] for a, w in k["rows"]]}
                               for name, k in saved["kinds"].items()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._kinds = {}

    def record(self, name: str, confidence: float, agreed: bool, *, model: str = "", human: bool = False) -> None:
        """Note whether the fast answer matched the teacher's, or a person's verdict (``human=True``).

        A different ``model`` starts from nothing: trust earned by one model says nothing about another.
        """
        if not (math.isfinite(confidence) and confidence >= self.policy.min_confidence):
            return
        with self._lock:
            kind = self._kinds.get(name)
            if kind is None or kind["model"] != model:
                kind = self._kinds[name] = {"model": model, "rows": []}
            kind["rows"].append([bool(agreed), self.policy.human_weight if human else 1.0])
            del kind["rows"][:-self.policy.window]
            self._save()

    def _agreement(self, rows: list[list[Any]]) -> float | None:
        recent = rows[-self.policy.window:]
        total = sum(w for _, w in recent)
        return sum(w for agreed, w in recent if agreed) / total if total else None

    def trusted(self, name: str, *, model: str = "") -> bool:
        with self._lock:
            kind = self._kinds.get(name)
            if kind is None or kind["model"] != model or len(kind["rows"][-self.policy.window:]) < self.policy.min_samples:
                return False
            return self._agreement(kind["rows"]) >= self.policy.min_agreement

    def needs_teacher(self, name: str, confidence: float, *, model: str = "") -> bool:
        """Ask before using a fast answer. True when it is not confident, not trusted, or due a spot check."""
        if not (math.isfinite(confidence) and confidence >= self.policy.min_confidence) or not self.trusted(name, model=model):
            return True
        with self._lock:
            self._served[name] = self._served.get(name, 0) + 1
            return self._served[name] % self.policy.spot_check_every == 0

    def report(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            kinds = {name: (k["model"], len(k["rows"]), self._agreement(k["rows"])) for name, k in self._kinds.items()}
        return {name: {"model": model, "compared": n, "agreement": None if a is None else round(a, 3),
                       "trusted": self.trusted(name, model=model)} for name, (model, n, a) in kinds.items()}

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(self.path.name + ".tmp")
        part.write_text(json.dumps({"kinds": self._kinds}), encoding="utf-8")
        os.replace(part, self.path)


@dataclass(frozen=True)
class TrustedAnswer:
    choice: str | None            # None: nothing may be relied on, escalate
    source: str                   # "system1" | "teacher" | "none"


def decide_with_trust(ledger: TrustLedger, controller: SystemOneController, question: DecisionQuestion, state: CanonicalState,
                      teacher: Callable[[DecisionQuestion, CanonicalState], str | None], *, model: str = "") -> TrustedAnswer:
    """Answer with System 1 where it has earned that, otherwise with ``teacher`` (and learn how the two compare).

    ``model`` identifies the fast model's version; it defaults to the backend's name. If a due spot check gets no
    answer from the teacher, the trusted fast answer is used.
    """
    fast = controller.decide(question, state)
    model = model or fast.backend
    usable = fast.passed_gate
    if usable and not ledger.needs_teacher(question.name, fast.confidence, model=model):
        return TrustedAnswer(fast.selected_choice, "system1")
    truth = teacher(question, state)
    if truth in question.choices:
        ledger.record(question.name, fast.confidence, truth == fast.selected_choice, model=model)
        return TrustedAnswer(truth, "teacher")
    if usable and ledger.trusted(question.name, model=model) and fast.confidence >= ledger.policy.min_confidence:
        return TrustedAnswer(fast.selected_choice, "system1")
    return TrustedAnswer(None, "none")
