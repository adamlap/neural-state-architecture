"""Earned trust for a fast decision path (System 1).

A fast model shadows a slower, stronger one (the teacher) and may answer alone only after the two have agreed often enough
on confident decisions of that kind. While trusted it is still spot-checked, so one that drifts loses the right again.

Overall agreement alone is not enough: a model that always gives the common answer agrees most of the time and is wrong on
every rare one. So each answer the teacher has given must be matched often enough too, and the overall share is judged by
its lower confidence bound rather than at face value.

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
from nsa.core.files import replace_file


@dataclass(frozen=True)
class TrustPolicy:
    min_confidence: float = 0.8   # less confident answers are never used alone, nor counted
    min_samples: int = 100        # compared decisions needed before trust can be given
    min_agreement: float = 0.95   # weighted share of them that must match
    window: int = 150             # only the most recent ones count
    spot_check_every: int = 20    # while trusted, one in this many goes to the teacher anyway
    human_weight: float = 5.0     # a person's verdict counts this many times a teacher's
    min_lower_bound: float = 0.9  # 95% Wilson lower bound on agreement (0 turns this off)
    min_class_agreement: float = 0.8   # each teacher answer must be matched this often (0 turns this off) ...
    class_window: int = 20        # ... over its own last cases, so a rare answer is not forgotten as common ones pile up
    recent: int = 10              # of this many latest comparisons ...
    recent_misses: int = 1        # ... more than this many wrong takes trust away at once (>= recent turns this off)

    def __post_init__(self) -> None:
        if not 0 < self.min_samples <= self.window:
            raise ValueError("need 0 < min_samples <= window, or trust could never be earned")
        if self.spot_check_every < 1:
            raise ValueError("spot_check_every must be at least 1: a trusted path is always checked")
        if not 0.0 <= self.min_lower_bound < 1.0 or not 0.0 <= self.min_class_agreement <= 1.0 or min(self.class_window, self.recent) < 1 or self.recent_misses < 0:
            raise ValueError("min_lower_bound, min_class_agreement, class_window, recent or recent_misses out of range")
        if not 0.0 < self.min_agreement <= 1.0 or not 0.0 <= self.min_confidence <= 1.0 or self.human_weight <= 0:
            raise ValueError("min_agreement, min_confidence or human_weight out of range")


def wilson_lower(share: float, n: int, z: float = 1.96) -> float:
    """Lower end of the 95% interval for a proportion: 100 of 100 gives 0.96, 95 of 100 gives 0.89."""
    if n <= 0:
        return 0.0
    spread = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return (share + z * z / (2 * n) - spread) / (1 + z * z / n)


class TrustLedger:
    """Per-decision-kind record of agreement. With ``path`` it survives restarts; an unreadable file means no trust."""

    def __init__(self, policy: TrustPolicy | None = None, path: str | os.PathLike[str] | None = None) -> None:
        self.policy = policy or TrustPolicy()
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._kinds: dict[str, dict[str, Any]] = {}   # name -> {"model": str, "rows": [[choice, truth, weight], ...], "answers": {truth: [[hit, weight], ...]}}
        self._served: dict[str, int] = {}
        if self.path and self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self._kinds = {str(name): {"model": str(k["model"]), "rows": [[str(c), str(t), float(w)] for c, t, w in k["rows"]],
                                           "answers": {str(t): [[bool(h), float(w)] for h, w in seen] for t, seen in k["answers"].items()}}
                               for name, k in saved["kinds"].items()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._kinds = {}

    def record(self, name: str, confidence: float, choice: str, truth: str, *, model: str = "", human: bool = False) -> None:
        """Note the fast ``choice`` next to ``truth``: the teacher's answer, or a person's verdict (``human=True``).

        A different ``model`` starts from nothing: trust earned by one model says nothing about another.
        """
        if not (math.isfinite(confidence) and confidence >= self.policy.min_confidence):
            return
        with self._lock:
            kind = self._kinds.get(name)
            if kind is None or kind["model"] != model:
                kind = self._kinds[name] = {"model": model, "rows": [], "answers": {}}
            weight = self.policy.human_weight if human else 1.0
            kind["rows"].append([str(choice), str(truth), weight])
            del kind["rows"][:-self.policy.window]
            seen = kind["answers"].setdefault(str(truth), [])
            seen.append([str(choice) == str(truth), weight])
            del seen[:-self.policy.class_window]
            self._save()

    def _judge(self, kind: dict[str, Any]) -> tuple[float | None, str]:
        """(weighted agreement, why not trusted - empty when it is)."""
        rows = kind["rows"]
        recent = rows[-self.policy.window:]
        total = sum(w for *_, w in recent)
        if not total:
            return None, "nothing compared yet"
        share = sum(w for c, t, w in recent if c == t) / total
        if len(recent) < self.policy.min_samples:
            return share, f"{len(recent)} of {self.policy.min_samples} comparisons"
        if share < self.policy.min_agreement:
            return share, f"agreement {share:.2f} below {self.policy.min_agreement:.2f}"
        # the bound uses the number of comparisons, not their weights, so a few heavy rows cannot make the sample look larger
        low = wilson_lower(share, len(recent))
        if low < self.policy.min_lower_bound:
            return share, f"too few comparisons to be sure (lower bound {low:.2f})"
        misses = sum(c != t for c, t, _ in recent[-self.policy.recent:])
        if misses > self.policy.recent_misses and self.policy.recent_misses < self.policy.recent:
            return share, f"{misses} of the last {self.policy.recent} wrong"
        for answer, seen in sorted(kind["answers"].items()):
            hit = sum(w for h, w in seen if h) / sum(w for _, w in seen)
            if hit < self.policy.min_class_agreement:
                return share, f"misses {answer!r} too often ({hit:.2f})"
        return share, ""

    def trusted(self, name: str, *, model: str = "") -> bool:
        with self._lock:
            kind = self._kinds.get(name)
            return kind is not None and kind["model"] == model and not self._judge(kind)[1]

    def needs_teacher(self, name: str, confidence: float, *, model: str = "") -> bool:
        """Ask before using a fast answer. True when it is not confident, not trusted, or due a spot check."""
        if not (math.isfinite(confidence) and confidence >= self.policy.min_confidence) or not self.trusted(name, model=model):
            return True
        with self._lock:
            self._served[name] = self._served.get(name, 0) + 1
            return self._served[name] % self.policy.spot_check_every == 0

    def report(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            out = {}
            for name, kind in self._kinds.items():
                share, why = self._judge(kind)
                out[name] = {"model": kind["model"], "compared": len(kind["rows"]), "agreement": None if share is None else round(share, 3),
                             "trusted": not why, "why_not": why}
            return out

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(self.path.name + ".tmp")
        part.write_text(json.dumps({"kinds": self._kinds}), encoding="utf-8")
        replace_file(part, self.path)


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
        ledger.record(question.name, fast.confidence, fast.selected_choice, truth, model=model)
        return TrustedAnswer(truth, "teacher")
    if usable and ledger.trusted(question.name, model=model) and fast.confidence >= ledger.policy.min_confidence:
        return TrustedAnswer(fast.selected_choice, "system1")
    return TrustedAnswer(None, "none")
