"""Adapters from NSA cognitive state to residency features."""
from __future__ import annotations

from typing import Any, Mapping


def cognitive_state_features(
    state: Any,
    *,
    semantic_context: str | None = None,
) -> dict[str, object]:
    """Convert read-only cognitive state and the active task into residency features.

    The semantic context is an optional relevance hint for geometric residency.
    It never becomes a tag and never changes policy or authority.
    """
    if state is None:
        uncertainty = 0.5
        tags: list[str] = []
        context_parts: list[str] = []
    elif isinstance(state, Mapping):
        uncertainty = float(state.get("uncertainty", 0.5))
        raw_tags = state.get("tags", ())
        tags = [str(item) for item in raw_tags] if isinstance(
            raw_tags, (list, tuple, set, frozenset)
        ) else []
        context_parts = [
            str(state[key]).strip()
            for key in ("semantic_context", "task", "goal")
            if isinstance(state.get(key), str) and str(state[key]).strip()
        ]
    else:
        uncertainty = float(getattr(state, "uncertainty", 0.5))
        goal = getattr(state, "goal", ())
        working = getattr(state, "working", ())
        tags = []
        if goal:
            tags.append("goal-active")
        if working:
            tags.append("working-state")
        context_parts = [goal.strip()] if isinstance(goal, str) and goal.strip() else []

    if uncertainty >= 0.75:
        tags.append("high-uncertainty")
    elif uncertainty <= 0.25:
        tags.append("low-uncertainty")

    if isinstance(semantic_context, str) and semantic_context.strip():
        context_parts.insert(0, semantic_context.strip())

    features: dict[str, object] = {
        "uncertainty": max(0.0, min(1.0, uncertainty)),
        "tags": tags,
    }
    context = " ".join(context_parts)
    if context:
        features["semantic_context"] = context[:4000]
    return features
