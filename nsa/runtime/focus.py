"""Runtime-owned selection of which goals and information needs get attention.

Models raise goals and needs; the runtime merges repeats, retires finished or
stale entries and decides which few are shown to the next cognitive cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Mapping, Sequence

from nsa.cognition.model import InformationNeedProposal

_FINISHED = frozenset({"done", "completed", "abandoned", "cancelled"})
_RAISED = "raised_at_cycle"
_NO_ID = frozenset({"", "none", "null", "n/a", "id none"})


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def need_key(question: str) -> str:
    return _normalise(question)


def goal_key(goal: Mapping[str, Any]) -> tuple[str, str] | None:
    """Identify a goal by ``id``, else by its ``goal`` text."""
    # Live models write placeholders such as "none"; those must not merge goals.
    identifier = str(goal.get("id") if goal.get("id") is not None else "").strip()
    if _normalise(identifier) not in _NO_ID:
        return "id", identifier
    text = goal.get("goal")
    return ("goal", _normalise(text)) if isinstance(text, str) and text.strip() else None


def _priority(goal: Mapping[str, Any]) -> float:
    value = goal.get("priority")
    if isinstance(value, (int, float)) and isfinite(value):
        return min(1.0, max(0.0, float(value)))
    return 0.5


@dataclass(frozen=True, slots=True)
class CognitiveFocus:
    """Deterministic attention policy over goals and information needs.

    ``need_ttl`` is the number of cognitive cycles a need survives without being
    raised again. Goals do not expire; a finished ``status`` retires them.
    """

    max_goals: int = 3
    max_needs: int = 3
    need_ttl: int = 8

    def __post_init__(self) -> None:
        if min(self.max_goals, self.max_needs, self.need_ttl) < 1:
            raise ValueError("focus limits must be >= 1")

    def merge_goals(
        self, current: Sequence[Mapping[str, Any]], updates: Sequence[Mapping[str, Any]]
    ) -> tuple[Mapping[str, Any], ...]:
        goals = list(current)
        for update in updates:
            key = goal_key(update)
            merged = dict(update)
            if key is not None:
                for index, existing in enumerate(goals):
                    if goal_key(existing) == key:
                        merged = {**goals.pop(index), **merged}
                        break
                else:
                    # A status-only update for an unknown goal carries nothing.
                    if "goal" not in merged and "status" in merged:
                        continue
            if _normalise(str(merged.get("status", ""))) not in _FINISHED:
                goals.append(merged)
        return tuple(goals)

    def merge_needs(
        self,
        current: Sequence[InformationNeedProposal],
        raised: Sequence[InformationNeedProposal],
        cycle: int,
    ) -> tuple[InformationNeedProposal, ...]:
        needs = {need_key(need.question): need for need in current}
        for need in raised:
            key = need_key(need.question)
            needs.pop(key, None)
            # The runtime sets the age, overriding anything the model supplied.
            needs[key] = replace(need, metadata={**need.metadata, _RAISED: cycle})
        return tuple(
            need for need in needs.values()
            if cycle - need.metadata.get(_RAISED, cycle) < self.need_ttl
        )

    def select_goals(self, goals: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
        """Highest priority first; newer entries win ties."""
        ranked = sorted(reversed(goals), key=_priority, reverse=True)
        return tuple(ranked[: self.max_goals])

    def select_needs(
        self, needs: Sequence[InformationNeedProposal]
    ) -> tuple[InformationNeedProposal, ...]:
        """Most urgent and informative first; newer entries win ties."""
        ranked = sorted(
            reversed(needs),
            key=lambda need: need.urgency + need.expected_information_gain,
            reverse=True,
        )
        return tuple(ranked[: self.max_needs])


__all__ = ["CognitiveFocus", "goal_key", "need_key"]
