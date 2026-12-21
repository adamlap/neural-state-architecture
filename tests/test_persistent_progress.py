from __future__ import annotations

import pytest

from nsa.runtime.persistent_progress import (
    PersistentProgressMonitor,
    ProgressMonitorSnapshot,
    ProgressSignal,
)


def signal(cycle: int, *, evidence: int = 0, resolved: int = 0,
           before: float | None = None, after: float | None = None,
           strategy: str = "search") -> ProgressSignal:
    return ProgressSignal(
        cycle=cycle,
        evidence_added=evidence,
        hypotheses_resolved=resolved,
        uncertainty_before=before,
        uncertainty_after=after,
        strategy=strategy,
    )


def test_progress_is_detected_from_external_evidence_deltas() -> None:
    monitor = PersistentProgressMonitor(patience=3)
    result = monitor.record(signal(1, evidence=1))
    assert result.progress_made
    assert not result.stalled
    assert result.reason == "objective progress observed"


def test_stagnation_requires_full_patience_window() -> None:
    monitor = PersistentProgressMonitor(patience=3, strategies=("search", "experiment"))
    assert not monitor.record(signal(1)).stalled
    assert not monitor.record(signal(2)).stalled
    result = monitor.record(signal(3))
    assert result.stalled
    assert result.stagnant_cycles == 3
    assert result.suggested_strategy == "experiment"


def test_uncertainty_reduction_counts_as_progress() -> None:
    monitor = PersistentProgressMonitor(patience=2, min_uncertainty_reduction=0.02)
    monitor.record(signal(1, before=0.8, after=0.7))
    result = monitor.record(signal(2, before=0.7, after=0.69))
    assert result.progress_made
    assert not result.stalled


def test_repeated_strategy_is_detected_and_suggests_alternative() -> None:
    monitor = PersistentProgressMonitor(
        patience=2, strategies=("search", "decompose", "experiment")
    )
    monitor.record(signal(1, evidence=1, strategy="search"))
    result = monitor.record(signal(2, evidence=1, strategy="search"))
    assert result.repeated_strategy
    assert not result.stalled
    assert result.suggested_strategy == "decompose"


def test_snapshot_round_trip_preserves_detection_window() -> None:
    monitor = PersistentProgressMonitor(patience=3, strategies=("search", "test"))
    monitor.record(signal(1))
    monitor.record(signal(2))
    snapshot = monitor.snapshot()

    restored = PersistentProgressMonitor(patience=3, strategies=("search", "test"))
    restored.restore(snapshot)
    result = restored.record(signal(3))
    assert result.stalled
    assert result.suggested_strategy == "test"


def test_restore_rejects_unknown_schema_and_non_monotonic_cycles() -> None:
    monitor = PersistentProgressMonitor(patience=2)
    with pytest.raises(ValueError, match="schema"):
        monitor.restore(ProgressMonitorSnapshot(99, ()))
    with pytest.raises(ValueError, match="increasing"):
        monitor.restore(ProgressMonitorSnapshot(1, (signal(2), signal(1))))


def test_invalid_signals_are_rejected() -> None:
    with pytest.raises(ValueError):
        ProgressSignal(cycle=0)
    with pytest.raises(ValueError):
        ProgressSignal(cycle=1, novelty=1.1)
    with pytest.raises(ValueError):
        ProgressSignal(cycle=1, uncertainty_before=0.5)
