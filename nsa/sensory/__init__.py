"""Continuous, modality-neutral sensory substrate for NSA.

Names load on first use, so the parts that need no PyTorch (signals, dynamics, attention, seasonal expectations,
situations, attribution) can be used without it; the runtime and CCE bridge still need it.
"""
from importlib import import_module

_WHERE = {
    "AttentionCandidate": "attention", "AttentionResult": "attention", "SalienceCompetition": "attention",
    "AudioFeatureEncoder": "adapters", "FrameFeatureEncoder": "adapters",
    "AssociationUpdate": "association", "TemporalAssociator": "association",
    "BackpressurePolicy": "bus", "BusClosedError": "bus", "NeuralEventBus": "bus", "NeuralSubscription": "bus",
    "FieldSnapshot": "dynamics", "PredictionResult": "dynamics", "PredictiveRegion": "dynamics", "TrailingField": "dynamics",
    "Modality": "signals", "NeuralSignal": "signals",
    "SensoryBatchResult": "runtime", "SensoryObservation": "runtime", "SensoryRuntime": "runtime",
    "SeasonalBaseline": "seasonal", "time_bin": "seasonal",
    "EventExpectations": "expectation", "MissedExpectation": "expectation",
    "SituationSpace": "situation", "attribute": "attribution", "Attribution": "attribution",
}
__all__ = sorted(_WHERE)


def __getattr__(name: str):
    if name not in _WHERE:
        raise AttributeError(name)
    value = getattr(import_module(f"nsa.sensory.{_WHERE[name]}"), name)
    globals()[name] = value
    return value
