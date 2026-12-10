"""Which inputs explain an aggregate: e.g. how many watts each switchable device adds to a house's total load.

``attribute`` fits ``aggregate ~ baseline + sum(weight_i * input_i)`` with non-negative weights (a device cannot draw
negative power) and gives each weight a range from block bootstrap resampling, so a device that was never on at a time
the aggregate could reveal it gets a wide range instead of a confident wrong number. Needs NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Attribution:
    name: str
    weight: float
    low: float          # 5th percentile over resamples
    high: float         # 95th percentile
    active_share: float  # share of samples where the input was non-zero

    @property
    def confident(self) -> bool:
        return self.low > 0.0 and self.active_share > 0.0


def _nnls(A, b, iterations: int = 3000):
    """Non-negative least squares by projected gradient with a step from the largest singular value (no SciPy)."""
    import numpy as np

    step = 1.0 / max(np.linalg.norm(A, 2) ** 2, 1e-12)
    x = np.zeros(A.shape[1])
    AtA, Atb = A.T @ A, A.T @ b
    for _ in range(iterations):
        x = np.maximum(0.0, x - step * (AtA @ x - Atb))
    return x


def attribute(aggregate: Sequence[float], inputs: Mapping[str, Sequence[float]], *, block: int = 96, resamples: int = 60,
              seed: int = 0) -> tuple[float, list[Attribution]]:
    """(baseline, per input) for aligned samples. ``block``: samples resampled together (one day of 15-minute slots)."""
    import numpy as np

    names = list(inputs)
    y = np.asarray(aggregate, dtype=float)
    X = np.column_stack([np.asarray(inputs[n], dtype=float) for n in names]) if names else np.zeros((len(y), 0))
    keep = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[keep], X[keep]
    if len(y) < 4:
        raise ValueError("need at least 4 complete samples")
    A = np.column_stack([np.ones(len(y)), X])
    fit = _nnls(A, y)
    rng = np.random.default_rng(seed)
    blocks = [np.arange(i, min(i + block, len(y))) for i in range(0, len(y), block)]
    draws = []
    for _ in range(resamples):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        draws.append(_nnls(A[idx], y[idx], 1500))
    draws = np.array(draws)
    out = [Attribution(n, float(fit[i + 1]), float(np.percentile(draws[:, i + 1], 5)), float(np.percentile(draws[:, i + 1], 95)),
                       float((X[:, i] != 0).mean())) for i, n in enumerate(names)]
    return float(fit[0]), sorted(out, key=lambda a: -a.weight)
