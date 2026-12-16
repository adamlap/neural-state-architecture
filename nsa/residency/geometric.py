"""Semantic geometry for task-aware neural residency prediction.

Geometry is an additional relevance signal, never a placement authority:
the existing residency policy still applies budgets, dependencies and costs.
"""
from __future__ import annotations

from math import exp, isfinite
from typing import Mapping, Sequence

from nsa.cognition.geometry import GeometricCognitiveSubstrate
from nsa.residency.predictor import ResidencyPredictor, normalize_counts
from nsa.residency.types import NeuralRegion


def _context_text(state: Mapping[str, object]) -> str:
    parts: list[str] = []
    for key in ("semantic_context", "task", "goal"):
        value = state.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    tags = state.get("tags", ())
    if isinstance(tags, str):
        tags = (tags,)
    if isinstance(tags, (list, tuple, set, frozenset)):
        parts.extend(str(tag) for tag in tags if str(tag).strip())
    return " ".join(parts)


def _region_text(region: NeuralRegion) -> str:
    parts = [region.region_id]
    if region.semantic_description.strip():
        parts.append(region.semantic_description.strip())
    parts.extend(region.semantic_tags)
    parts.extend(region.parameter_prefixes)
    parts.extend(f"depends on {item}" for item in region.dependencies)
    if region.layer_index is not None:
        parts.append(f"layer {region.layer_index}")
    return " ".join(str(item) for item in parts if str(item).strip())


class GeometricResidencyPredictor(ResidencyPredictor):
    """Blend semantic task-to-region similarity with execution prediction.

    The embedder must use one stable model/version for both tasks and region
    descriptions. Without semantic task text, this predictor falls back to the
    baseline predictor unchanged.
    """

    def __init__(
        self,
        embed,
        *,
        baseline: ResidencyPredictor | None = None,
        geometry_weight: float = 0.35,
        temperature: float = 0.15,
        max_regions: int = 4096,
    ) -> None:
        if not isfinite(geometry_weight) or not 0.0 <= geometry_weight <= 1.0:
            raise ValueError("geometry_weight must be finite and in [0, 1]")
        if not isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        self.geometry = GeometricCognitiveSubstrate(
            embed, metric="cosine", max_points=max_regions,
        )
        self.baseline = baseline
        self.geometry_weight = float(geometry_weight)
        self.temperature = float(temperature)
        self._region_signatures: dict[str, str] = {}

    def observe(self, previous: str | None, current: str, state=None) -> None:
        if self.baseline is None:
            return
        if hasattr(self.baseline, "observe"):
            self.baseline.observe(previous, current, state)
        elif hasattr(self.baseline, "observe_transition"):
            self.baseline.observe_transition(previous, current)

    def observe_transition(self, previous: str | None, current: str) -> None:
        if self.baseline is not None and hasattr(self.baseline, "observe_transition"):
            self.baseline.observe_transition(previous, current)

    def _sync_regions(self, regions: Sequence[NeuralRegion]) -> None:
        active = {region.region_id for region in regions}
        for stale in set(self._region_signatures) - active:
            self.geometry.remove_source(stale)
            self._region_signatures.pop(stale, None)

        pending: list[tuple[NeuralRegion, str]] = []
        for region in regions:
            descriptor = _region_text(region)
            if self._region_signatures.get(region.region_id) == descriptor:
                continue
            self.geometry.remove_source(region.region_id)
            pending.append((region, descriptor))

        # Batch only changed descriptors. This avoids one embedder/model call
        # per region when a model is first registered or its layout changes.
        if pending:
            vectors = self.geometry.encode_many([descriptor for _, descriptor in pending])
            for (region, descriptor), vector in zip(pending, vectors, strict=True):
                self.geometry.add_vector(
                    f"region:{region.region_id}", vector,
                    source_id=region.region_id,
                )
                self._region_signatures[region.region_id] = descriptor

    def predict(
        self,
        regions: Sequence[NeuralRegion],
        state: Mapping[str, object],
        current_region: str | None = None,
    ) -> dict[str, float]:
        if not regions:
            return {}
        baseline_scores: dict[str, float] = {}
        if self.baseline is not None:
            baseline_scores = normalize_counts(
                self.baseline.predict(regions, state, current_region)
            )

        if self.geometry_weight == 0.0:
            return baseline_scores or {region.region_id: 0.0 for region in regions}

        context = _context_text(state)
        if not context:
            return baseline_scores or {region.region_id: 0.0 for region in regions}

        self._sync_regions(regions)
        matches = self.geometry.query(context, top_k=len(regions))
        if not matches:
            return baseline_scores or {region.region_id: 0.0 for region in regions}

        logits = {
            match.source_id: match.score / self.temperature
            for match in matches
        }
        peak = max(logits.values())
        weights = {key: exp(value - peak) for key, value in logits.items()}
        geometric_scores = normalize_counts(weights)

        if not baseline_scores:
            return geometric_scores
        baseline_weight = 1.0 - self.geometry_weight
        total_weight = baseline_weight + self.geometry_weight
        return {
            region.region_id: (
                baseline_weight * baseline_scores.get(region.region_id, 0.0)
                + self.geometry_weight * geometric_scores.get(region.region_id, 0.0)
            ) / total_weight
            for region in regions
        }


__all__ = ["GeometricResidencyPredictor"]
