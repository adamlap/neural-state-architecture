"""Moments as points in a space where similar situations are close, for recalling "the last time it was like this".

The CCE bridge folds signals in with a hash: fast and stable, but two similar moments land nowhere near each other.
``SituationSpace`` learns a projection from recorded moments instead (standardise each reading, then principal
components), so distance means something and past moments can be looked up. Needs NumPy.
"""
from __future__ import annotations

from typing import Sequence


class SituationSpace:
    def __init__(self, dimensions: int = 8, *, max_moments: int = 20000) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        self.dimensions, self.max_moments = dimensions, max_moments
        self.names: list[str] = []
        self._fit = None

    def fit(self, names: Sequence[str], rows: Sequence[Sequence[float]], times: Sequence[float]) -> "SituationSpace":
        """``rows[i][j]`` is reading ``names[j]`` at ``times[i]`` (missing: NaN, filled with that reading's usual value)."""
        import numpy as np

        X = np.asarray(rows, dtype=float)[-self.max_moments:]
        t = np.asarray(times, dtype=float)[-self.max_moments:]
        if X.ndim != 2 or X.shape[1] != len(names) or len(t) != len(X) or len(X) < 3:
            raise ValueError("need at least 3 moments, one row per time and one column per name")
        mean = np.nanmean(X, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        X = np.where(np.isfinite(X), X, mean)
        scale = X.std(axis=0)
        scale = np.where(scale > 1e-9, scale, 1.0)
        Z = (X - mean) / scale
        _, singular, vt = np.linalg.svd(Z, full_matrices=False)
        k = min(self.dimensions, vt.shape[0])
        self.names = list(names)
        self._fit = {"mean": mean, "scale": scale, "basis": vt[:k], "points": Z @ vt[:k].T, "times": t,
                     "explained": float((singular[:k] ** 2).sum() / max((singular ** 2).sum(), 1e-12))}
        return self

    @property
    def explained(self) -> float:
        """Share of the variation the projection keeps."""
        return self._fit["explained"] if self._fit else 0.0

    def project(self, row: Sequence[float]):
        import numpy as np

        if self._fit is None:
            raise RuntimeError("fit first")
        x = np.asarray(row, dtype=float)
        x = np.where(np.isfinite(x), x, self._fit["mean"])
        return ((x - self._fit["mean"]) / self._fit["scale"]) @ self._fit["basis"].T

    def similar(self, row: Sequence[float], k: int = 5, *, exclude_near: float | None = None, at: float | None = None) -> list[tuple[float, float]]:
        """The ``k`` closest recorded moments as (time, distance), skipping those within ``exclude_near`` of ``at``,
        and keeping only one per ``exclude_near`` stretch so one long evening does not fill the list."""
        import numpy as np

        point = self.project(row)
        distances = np.linalg.norm(self._fit["points"] - point, axis=1)
        out: list[tuple[float, float]] = []
        for i in np.argsort(distances):
            t = float(self._fit["times"][i])
            if exclude_near and ((at is not None and abs(t - at) < exclude_near) or any(abs(t - u) < exclude_near for u, _ in out)):
                continue
            out.append((t, float(distances[i])))
            if len(out) == k:
                break
        return out
