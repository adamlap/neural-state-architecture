"""Small, provider-neutral geometric substrate for governed cognition.

Stores caller-supplied embeddings. It does not invent semantic vectors, learn a
manifold, or grant authority. It provides bounded metric retrieval and
observable trajectories over admitted representations.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Callable, Sequence

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _vector(values: Sequence[float], *, dimension: int | None = None) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or not all(isfinite(value) for value in result):
        raise ValueError("geometric vectors must be non-empty and finite")
    if dimension is not None and len(result) != dimension:
        raise ValueError(f"vector dimension {len(result)} does not match {dimension}")
    return result


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise ValueError("cosine geometry does not accept zero vectors")
    return dot / (left_norm * right_norm)


@dataclass(frozen=True, slots=True)
class GeometricPoint:
    """An embedding linked to the governed record from which it was derived."""
    record_id: str
    source_id: str
    vector: tuple[float, ...]
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class GeometricMatch:
    """A ranked point. Scores are higher-is-better for every metric."""
    record_id: str
    source_id: str
    score: float
    confidence: float


@dataclass(frozen=True, slots=True)
class GeometricTrajectory:
    """Summary of recent embedded observations, not learned dynamics."""
    steps: int
    dimension: int
    centroid: tuple[float, ...]
    displacement: float
    path_length: float
    directional_coherence: float


class GeometricCognitiveSubstrate:
    """Bounded geometric index and trajectory tracker.

    The embedder is supplied by the application. Geometry is meaningful only
    within one compatible embedding model/version.
    """

    def __init__(
        self,
        embed: Embedder,
        *,
        metric: str = "cosine",
        max_points: int = 4096,
        trajectory_window: int = 128,
    ) -> None:
        if not callable(embed):
            raise TypeError("embed must be callable")
        if metric not in {"cosine", "euclidean"}:
            raise ValueError("metric must be 'cosine' or 'euclidean'")
        if max_points <= 0 or trajectory_window <= 1:
            raise ValueError("max_points must be positive and trajectory_window > 1")
        self.embed = embed
        self.metric = metric
        self.max_points = int(max_points)
        self.trajectory_window = int(trajectory_window)
        self._points: dict[str, GeometricPoint] = {}
        self._order: list[str] = []
        self._trajectory: list[tuple[str, tuple[float, ...]]] = []
        self._dimension: int | None = None

    @property
    def size(self) -> int:
        return len(self._points)

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def encode_many(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        items = tuple(texts)
        if not items or any(not isinstance(text, str) or not text.strip() for text in items):
            raise ValueError("geometric texts must be non-empty strings")
        encoded = self.embed(items)
        if len(encoded) != len(items):
            raise ValueError("embedder must return exactly one vector per input")
        dimension = self._dimension
        vectors = []
        for item in encoded:
            vector = _vector(item, dimension=dimension)
            dimension = len(vector) if dimension is None else dimension
            vectors.append(vector)
        return tuple(vectors)

    def encode(self, text: str) -> tuple[float, ...]:
        return self.encode_many((text,))[0]

    def add_vector(
        self,
        record_id: str,
        vector: Sequence[float],
        *,
        source_id: str | None = None,
        confidence: float = 1.0,
    ) -> GeometricPoint:
        """Index an already encoded vector without invoking the embedder."""
        if not record_id:
            raise ValueError("record_id is required")
        if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        encoded = _vector(vector, dimension=self._dimension)
        if self.metric == "cosine" and sum(value * value for value in encoded) == 0.0:
            raise ValueError("cosine geometry does not accept zero vectors")
        point = GeometricPoint(record_id, source_id or record_id, encoded, confidence)
        if record_id in self._points:
            self._order.remove(record_id)
        elif self._dimension is None:
            self._dimension = len(encoded)
        self._points[record_id] = point
        self._order.append(record_id)
        while len(self._order) > self.max_points:
            expired = self._order.pop(0)
            self._points.pop(expired, None)
        return point

    def add(
        self,
        record_id: str,
        text: str,
        *,
        source_id: str | None = None,
        confidence: float = 1.0,
    ) -> GeometricPoint:
        return self.add_vector(
            record_id, self.encode(text), source_id=source_id, confidence=confidence,
        )

    def observe(self, observation_id: str, text: str) -> tuple[float, ...]:
        if not observation_id:
            raise ValueError("observation_id is required")
        vector = self.encode(text)
        if self._dimension is None:
            self._dimension = len(vector)
        self._trajectory.append((observation_id, vector))
        self._trajectory = self._trajectory[-self.trajectory_window:]
        return vector

    def remove_source(self, source_id: str) -> int:
        """Remove cached points and trajectory samples derived from a source."""
        removed = [key for key, point in self._points.items() if point.source_id == source_id]
        for key in removed:
            self._points.pop(key, None)
            self._order.remove(key)
        before = len(self._trajectory)
        self._trajectory = [item for item in self._trajectory if item[0] != source_id]
        return len(removed) + before - len(self._trajectory)

    def _rank_vector(self, query: tuple[float, ...], top_k: int) -> tuple[GeometricMatch, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self._dimension is not None and len(query) != self._dimension:
            raise ValueError("query vector dimension does not match the geometric space")
        if not self._points:
            return ()
        matches = []
        for point in self._points.values():
            if self.metric == "cosine":
                score = _cosine(query, point.vector)
            else:
                distance = sqrt(sum((a - b) ** 2 for a, b in zip(query, point.vector, strict=True)))
                score = -distance
            matches.append(GeometricMatch(point.record_id, point.source_id, score, point.confidence))
        matches.sort(key=lambda item: (-item.score, item.record_id))
        return tuple(matches[:top_k])

    def query(self, text: str, *, top_k: int = 5) -> tuple[GeometricMatch, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._points:
            return ()
        return self._rank_vector(self.encode(text), top_k)

    def analogy(self, a: str, b: str, c: str, *, top_k: int = 5) -> tuple[GeometricMatch, ...]:
        """Solve a:b :: c:? with the vector offset b - a + c.

        This is a representation-space transformation, not causal inference.
        Its quality depends entirely on the supplied embedding model.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._points:
            return ()
        va, vb, vc = self.encode_many((a, b, c))
        transformed = _vector(
            tuple(bv - av + cv for av, bv, cv in zip(va, vb, vc, strict=True)),
            dimension=self._dimension,
        )
        return self._rank_vector(transformed, top_k)

    def trajectory(self) -> GeometricTrajectory | None:
        if not self._trajectory:
            return None
        vectors = [item[1] for item in self._trajectory]
        dimension = len(vectors[0])
        centroid = tuple(sum(vector[i] for vector in vectors) / len(vectors) for i in range(dimension))
        path = sum(
            sqrt(sum((b - a) ** 2 for a, b in zip(left, right, strict=True)))
            for left, right in zip(vectors, vectors[1:])
        )
        displacement = (
            sqrt(sum((b - a) ** 2 for a, b in zip(vectors[0], vectors[-1], strict=True)))
            if len(vectors) > 1 else 0.0
        )
        coherence = displacement / path if path > 0.0 else 1.0
        return GeometricTrajectory(
            steps=len(vectors), dimension=dimension, centroid=centroid,
            displacement=displacement, path_length=path,
            directional_coherence=min(1.0, max(0.0, coherence)),
        )


__all__ = [
    "GeometricCognitiveSubstrate", "GeometricMatch", "GeometricPoint",
    "GeometricTrajectory",
]
