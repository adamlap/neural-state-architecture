"""Continuous, modality-neutral sensory substrate for NSA."""
from nsa.sensory.attention import AttentionCandidate, AttentionResult, SalienceCompetition
from nsa.sensory.adapters import AudioFeatureEncoder, FrameFeatureEncoder
from nsa.sensory.association import AssociationUpdate, TemporalAssociator
from nsa.sensory.bus import BackpressurePolicy, BusClosedError, NeuralEventBus, NeuralSubscription
from nsa.sensory.dynamics import FieldSnapshot, PredictionResult, PredictiveRegion, TrailingField
from nsa.sensory.signals import Modality, NeuralSignal
from nsa.sensory.runtime import SensoryBatchResult, SensoryObservation, SensoryRuntime

__all__ = [
    "AttentionCandidate", "AttentionResult", "SalienceCompetition",
    "AudioFeatureEncoder", "FrameFeatureEncoder", "AssociationUpdate", "TemporalAssociator",
    "BackpressurePolicy", "BusClosedError", "NeuralEventBus", "NeuralSubscription",
    "FieldSnapshot", "PredictionResult", "PredictiveRegion", "TrailingField",
    "Modality", "NeuralSignal",
    "SensoryBatchResult", "SensoryObservation", "SensoryRuntime",
]
