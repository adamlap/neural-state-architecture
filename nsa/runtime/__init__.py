"""
nsa.runtime
===========

Lazy public API for NSA runtime components.

Keeping exports lazy lets provider-neutral cognitive orchestration and typed
contracts load without importing optional tensor, transformer or sensor stacks.
Individual implementations are imported only when their names are requested.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "ContinuousSubstrateRuntime": ("nsa.runtime.cce_adapter", "ContinuousSubstrateRuntime"),
    "SubstrateTransition": ("nsa.runtime.cce_adapter", "SubstrateTransition"),
    "SubstrateTransitionConfig": ("nsa.runtime.cce_adapter", "SubstrateTransitionConfig"),
    "AdaptiveSalienceGate": ("nsa.runtime.cce_salience", "AdaptiveSalienceGate"),
    "SalienceDecision": ("nsa.runtime.cce_salience", "SalienceDecision"),
    "SalienceObservation": ("nsa.runtime.cce_salience", "SalienceObservation"),
    "CCEStatus": ("nsa.runtime.continuous_engine", "CCEStatus"),
    "ContinuousCognitiveEngine": ("nsa.runtime.continuous_engine", "ContinuousCognitiveEngine"),
    "ContinuousFieldStatus": ("nsa.runtime.continuous_state_field", "ContinuousFieldStatus"),
    "ContinuousStateField": ("nsa.runtime.continuous_state_field", "ContinuousStateField"),
    "ContinuousRuntimeStatus": ("nsa.runtime.continuous_supervisor", "ContinuousRuntimeStatus"),
    "ContinuousRuntimeSupervisor": ("nsa.runtime.continuous_supervisor", "ContinuousRuntimeSupervisor"),
    "CognitiveRuntime": ("nsa.runtime.engine", "CognitiveRuntime"),
    "ExecutionContext": ("nsa.runtime.engine", "ExecutionContext"),
    "MaintenanceResult": ("nsa.runtime.phantom_maintenance", "MaintenanceResult"),
    "PhantomMaintenanceLoop": ("nsa.runtime.phantom_maintenance", "PhantomMaintenanceLoop"),
    "maintain": ("nsa.runtime.phantom_maintenance", "maintain"),
    "PredictionMetrics": ("nsa.runtime.predictive_dynamics", "PredictionMetrics"),
    "StatePredictor": ("nsa.runtime.predictive_dynamics", "StatePredictor"),
    "prediction_metrics": ("nsa.runtime.predictive_dynamics", "prediction_metrics"),
    "train_predictor": ("nsa.runtime.predictive_dynamics", "train_predictor"),
    "NSATypedRuntime": ("nsa.runtime.typed_runtime", "NSATypedRuntime"),
    "RuntimeGeneration": ("nsa.runtime.typed_runtime", "RuntimeGeneration"),
    "NSAPolicyRuntime": ("nsa.runtime.policy_runtime", "NSAPolicyRuntime"),
    "PolicyRuntimeResult": ("nsa.runtime.policy_runtime", "PolicyRuntimeResult"),
    "CanonicalCognitiveFeedback": ("nsa.runtime.canonical_feedback", "CanonicalCognitiveFeedback"),
    "CanonicalCognitiveSnapshot": ("nsa.runtime.canonical_feedback", "CanonicalCognitiveSnapshot"),
    "CanonicalFeedbackResult": ("nsa.runtime.canonical_feedback", "CanonicalFeedbackResult"),
    "NSAOperatingRuntime": ("nsa.runtime.operating_runtime", "NSAOperatingRuntime"),
    "OperatingRuntimeMetrics": ("nsa.runtime.operating_runtime", "OperatingRuntimeMetrics"),
    "OperatingRuntimeStep": ("nsa.runtime.operating_runtime", "OperatingRuntimeStep"),
    "RuntimeLifecycle": ("nsa.runtime.operating_runtime", "RuntimeLifecycle"),
    "AnticipationAssessment": ("nsa.runtime.anticipation", "AnticipationAssessment"),
    "AnticipationState": ("nsa.runtime.anticipation", "AnticipationState"),
    "AnticipatoryController": ("nsa.runtime.anticipation", "AnticipatoryController"),
    "encode_runtime_state": ("nsa.runtime.anticipation", "encode_runtime_state"),
    "AdaptiveDepthAllocator": ("nsa.runtime.allocation", "AdaptiveDepthAllocator"),
    "AllocationInputs": ("nsa.runtime.allocation", "AllocationInputs"),
    "CognitiveAllocator": ("nsa.runtime.allocation", "CognitiveAllocator"),
    "ConfidenceAllocator": ("nsa.runtime.allocation", "ConfidenceAllocator"),
    "answer_probability": ("nsa.runtime.allocation", "answer_probability"),
    "DecisionRecord": ("nsa.runtime.allocation", "DecisionRecord"),
    "Depth": ("nsa.runtime.allocation", "Depth"),
    "FixedDepthAllocator": ("nsa.runtime.allocation", "FixedDepthAllocator"),
    "StrategyPerformance": ("nsa.runtime.allocation", "StrategyPerformance"),
    "CognitiveFocus": ("nsa.runtime.focus", "CognitiveFocus"),
    "MemoryRetriever": ("nsa.runtime.retrieval", "MemoryRetriever"),
    "LatentSlot": ("nsa.cognition.latent_state", "LatentSlot"),
    "LatentState": ("nsa.cognition.latent_state", "LatentState"),
    "LatentTransformersModel": ("nsa.runtime.latent_model", "LatentTransformersModel"),
    "InformationSeeker": ("nsa.runtime.seeking", "InformationSeeker"),
    "TransformersEmbedder": ("nsa.runtime.embedders", "TransformersEmbedder"),
    "ActionAuthorizer": ("nsa.runtime.unified_runtime", "ActionAuthorizer"),
    "ActionExecutor": ("nsa.runtime.unified_runtime", "ActionExecutor"),
    "CognitiveRuntimeState": ("nsa.runtime.unified_runtime", "CognitiveRuntimeState"),
    "CognitiveRuntimeStep": ("nsa.runtime.unified_runtime", "CognitiveRuntimeStep"),
    "PredictionCalibration": ("nsa.runtime.unified_runtime", "PredictionCalibration"),
    "DenyActions": ("nsa.runtime.unified_runtime", "DenyActions"),
    "RuntimeSelfModel": ("nsa.runtime.unified_runtime", "RuntimeSelfModel"),
    "UnifiedCognitiveRuntime": ("nsa.runtime.unified_runtime", "UnifiedCognitiveRuntime"),
    "GovernedCognitiveRuntime": ("nsa.runtime.governed_cognitive", "GovernedCognitiveRuntime"),
    "PersistentCognitionRunner": ("nsa.runtime.persistent_cognition", "PersistentCognitionRunner"),
    "PersistentGoal": ("nsa.runtime.persistent_cognition", "PersistentGoal"),
    "PersistentGoalCheckpoint": ("nsa.runtime.persistent_cognition", "PersistentGoalCheckpoint"),
    "PersistentRunResult": ("nsa.runtime.persistent_cognition", "PersistentRunResult"),
    "ProgressSignal": ("nsa.runtime.persistent_progress", "ProgressSignal"),
    "ProgressAssessment": ("nsa.runtime.persistent_progress", "ProgressAssessment"),
    "ProgressMonitorSnapshot": ("nsa.runtime.persistent_progress", "ProgressMonitorSnapshot"),
    "PersistentProgressMonitor": ("nsa.runtime.persistent_progress", "PersistentProgressMonitor"),
    "GeometricStrategySelector": ("nsa.runtime.persistent_strategy", "GeometricStrategySelector"),
    "StrategyExperience": ("nsa.runtime.persistent_strategy", "StrategyExperience"),
    "StrategyScore": ("nsa.runtime.persistent_strategy", "StrategyScore"),
    "StrategyRecommendation": ("nsa.runtime.persistent_strategy", "StrategyRecommendation"),
    "StrategySelectorSnapshot": ("nsa.runtime.persistent_strategy", "StrategySelectorSnapshot"),
    "encode_runtime_context": ("nsa.runtime.persistent_strategy", "encode_runtime_context"),
    "IntegratedCognitiveRuntime": ("nsa.runtime.integrated_runtime", "IntegratedCognitiveRuntime"),
    "IntegratedRuntimeRevision": ("nsa.runtime.integrated_runtime", "IntegratedRuntimeRevision"),
    "IntegratedRuntimeSnapshot": ("nsa.runtime.integrated_runtime", "IntegratedRuntimeSnapshot"),
    "IntegratedCognitiveStep": ("nsa.runtime.integrated_runtime", "IntegratedCognitiveStep"),
    "IntegratedObservation": ("nsa.runtime.integrated_runtime", "IntegratedObservation"),
    "GeometricCognitiveSubstrate": ("nsa.cognition.geometry", "GeometricCognitiveSubstrate"),
    "GeometricMatch": ("nsa.cognition.geometry", "GeometricMatch"),
    "GeometricPoint": ("nsa.cognition.geometry", "GeometricPoint"),
    "GeometricTrajectory": ("nsa.cognition.geometry", "GeometricTrajectory"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    value = getattr(import_module(target[0]), target[1])
    globals()[name] = value
    return value
