"""
nsa.runtime
===========
Trusted Cognitive Runtime for NSA Autonomous Execution.
"""

from .cce_adapter import ContinuousSubstrateRuntime, SubstrateTransition, SubstrateTransitionConfig
from .cce_salience import AdaptiveSalienceGate, SalienceDecision, SalienceObservation
from .continuous_engine import CCEStatus, ContinuousCognitiveEngine
from .continuous_state_field import ContinuousFieldStatus, ContinuousStateField
from .continuous_supervisor import ContinuousRuntimeStatus, ContinuousRuntimeSupervisor
from .engine import CognitiveRuntime, ExecutionContext
from .phantom_maintenance import MaintenanceResult, PhantomMaintenanceLoop, maintain
from .predictive_dynamics import PredictionMetrics, StatePredictor, prediction_metrics, train_predictor
from .typed_runtime import NSATypedRuntime, RuntimeGeneration
from .policy_runtime import NSAPolicyRuntime, PolicyRuntimeResult
from .operating_runtime import (
    NSAOperatingRuntime, OperatingRuntimeMetrics, OperatingRuntimeStep, RuntimeLifecycle,
)
from .unified_runtime import (
    ActionAuthorizer, ActionExecutor, CognitiveRuntimeState, CognitiveRuntimeStep,
    DenyActions, RuntimeSelfModel, UnifiedCognitiveRuntime,
)

__all__ = [
    "CCEStatus", "ContinuousCognitiveEngine", "ContinuousFieldStatus", "ContinuousStateField",
    "ContinuousSubstrateRuntime", "ContinuousRuntimeStatus", "ContinuousRuntimeSupervisor",
    "CognitiveRuntime", "ExecutionContext", "NSATypedRuntime", "RuntimeGeneration",
    "SubstrateTransition", "SubstrateTransitionConfig", "PredictionMetrics", "StatePredictor",
    "prediction_metrics", "train_predictor", "AdaptiveSalienceGate", "SalienceDecision",
    "SalienceObservation", "MaintenanceResult", "PhantomMaintenanceLoop", "maintain",
    "NSAPolicyRuntime", "PolicyRuntimeResult", "NSAOperatingRuntime",
    "OperatingRuntimeMetrics", "OperatingRuntimeStep", "RuntimeLifecycle",
    "ActionAuthorizer", "ActionExecutor", "CognitiveRuntimeState", "CognitiveRuntimeStep",
    "DenyActions", "RuntimeSelfModel", "UnifiedCognitiveRuntime",
]
