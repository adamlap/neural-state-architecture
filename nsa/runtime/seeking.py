"""Runtime-initiated evidence gathering for high-value information needs.

This only *proposes* an action. It goes through the same registry check and
authorizer as a model-proposed action, and is limited to reversible tools that
declare no side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Sequence

from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import InformationNeedProposal
from nsa.cognition.tools import ToolSpec
from nsa.runtime.focus import need_key


@dataclass(frozen=True, slots=True)
class InformationSeeker:
    """Pick at most one need worth gathering evidence for, and a tool for it.

    A need qualifies when its expected information gain or urgency reaches the
    threshold and a safe tool offers one of its preferred capabilities. A need
    that was just sought waits ``retry_after`` cycles before being tried again.
    """

    min_gain: float = 0.5
    min_urgency: float = 0.7
    retry_after: int = 8

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_gain <= 1.0 and 0.0 <= self.min_urgency <= 1.0):
            raise ValueError("seeking thresholds must be in [0, 1]")
        if self.retry_after < 1:
            raise ValueError("retry_after must be >= 1")

    def plan(
        self,
        needs: Sequence[InformationNeedProposal],
        tools: Sequence[ToolSpec],
        recently_sought: Collection[str],
    ) -> tuple[InformationNeedProposal, ActionCandidate] | None:
        ranked = sorted(
            reversed(needs),
            key=lambda need: need.urgency + need.expected_information_gain,
            reverse=True,
        )
        for need in ranked:
            if need_key(need.question) in recently_sought:
                continue
            if need.expected_information_gain < self.min_gain and need.urgency < self.min_urgency:
                continue
            usable = [
                tool for tool in tools
                if tool.capability in need.preferred_capabilities
                and tool.reversible and not tool.side_effect
            ]
            if usable:
                tool = min(usable, key=lambda item: item.risk)
                return need, ActionCandidate(
                    payload={"question": need.question},
                    expected_utility=need.expected_information_gain,
                    **tool.to_action_defaults(),
                )
        return None


__all__ = ["InformationSeeker"]
