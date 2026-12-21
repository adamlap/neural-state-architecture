"""Cognition package with a lightweight canonical control plane.

Protocols and deliberation are always importable. The historical tensor-based
substrate is loaded lazily so CCE can operate without PyTorch.
"""
from .interfaces import ActionCandidate, ActionSelector, BeliefUpdater, InformationGainModel, PredictionError, Predictor, Prediction
from .deliberation import DeliberationDecision, InformationNeed, InformationSeekingPlanner, UncertaintyDrivenDeliberator
from .model import CognitiveContext, CognitiveModel, CognitiveProposal, InformationNeedProposal
from .tools import ToolRegistry, ToolSpec
__all__ = [
    "ActionCandidate", "ActionSelector", "BeliefUpdater", "InformationGainModel", "Prediction", "PredictionError", "Predictor",
    "DeliberationDecision", "InformationNeed", "InformationSeekingPlanner", "UncertaintyDrivenDeliberator",
    "LatentCognitiveField", "LatentFieldConfig", "LatentThoughtVector", "CounterfactualSimulator", "CounterfactualBranch", "CounterfactualEvaluation", "SystemOneDecisionEngine", "TypedDecisionSchema", "CalibratedDecision", "CognitiveContext", "CognitiveModel", "CognitiveProposal", "InformationNeedProposal", "ToolRegistry", "ToolSpec",
    "ChoiceDecisionHead", "DecisionHeadResult", "ScoreDecisionHead", "VerifyDecisionHead",
    "DecisionQuestion", "SystemOneDecision", "SystemOneTick", "SystemOneController", "DeterministicSystemOneBackend", "CallableSystemOneBackend", "SystemOneBackend", "DynamicsFit", "LearnedGeometricDynamics", "ContextualTransition", "ContextualDynamicsFit", "DynamicsRoute", "ContextualGeometricDynamics", "TrajectoryCandidate", "TemporalPrediction", "TrajectoryFit", "PredictionError", "TemporalTrajectoryMemory",
    "FrozenCausalLMLogitBackend", "TrustPolicy", "TrustLedger", "TrustedAnswer", "decide_with_trust",
    "CognitiveMetrics", "CognitiveState", "CognitiveSubstrate", "CognitiveSwitches", "IntegrationGraph",
    "PredictionState", "SelfModelState", "WorkspaceCandidate", "WorkspaceState",
]

_LAZY = {
    **{
        name: ("nsa.cognition.substrate", name)
        for name in ("CognitiveMetrics", "CognitiveState", "CognitiveSubstrate", "CognitiveSwitches",
                     "IntegrationGraph", "PredictionState", "SelfModelState", "WorkspaceCandidate", "WorkspaceState")
    },
    **{
        name: ("nsa.cognition.latent_field", name)
        for name in ("LatentCognitiveField", "LatentFieldConfig", "LatentThoughtVector")
    },
    **{
        name: ("nsa.cognition.counterfactual", name)
        for name in ("CounterfactualSimulator", "CounterfactualBranch", "CounterfactualEvaluation")
    },
    **{
        name: ("nsa.cognition.system_one", name)
        for name in ("SystemOneDecisionEngine", "TypedDecisionSchema", "CalibratedDecision")
    },
    **{
        name: ("nsa.cognition.system_one_runtime", name)
        for name in ("DecisionQuestion", "SystemOneDecision", "SystemOneTick", "SystemOneController", "DeterministicSystemOneBackend", "CallableSystemOneBackend", "SystemOneBackend")
    },
    "FrozenCausalLMLogitBackend": ("nsa.cognition.system_one_hf", "FrozenCausalLMLogitBackend"),
    **{name: ("nsa.cognition.decision_heads", name) for name in ("ChoiceDecisionHead", "DecisionHeadResult", "ScoreDecisionHead", "VerifyDecisionHead")},
    **{name: ("nsa.cognition.geometric_dynamics", name) for name in ("DynamicsFit", "LearnedGeometricDynamics")},
    **{name: ("nsa.cognition.contextual_dynamics", name) for name in ("ContextualTransition", "ContextualDynamicsFit", "DynamicsRoute", "ContextualGeometricDynamics")},
    **{name: ("nsa.cognition.temporal_trajectory", name) for name in ("TrajectoryCandidate", "TemporalPrediction", "TrajectoryFit", "PredictionError", "TemporalTrajectoryMemory")},
    **{name: ("nsa.cognition.trust", name) for name in ("TrustPolicy", "TrustLedger", "TrustedAnswer", "decide_with_trust")},
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None: raise AttributeError(name)
    import importlib
    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value
