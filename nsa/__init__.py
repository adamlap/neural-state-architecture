"""Neural State Architecture public API.

The canonical control plane is importable without PyTorch. Agent/model APIs
remain available through lazy attributes and therefore only load neural
implementations when explicitly requested.
"""
from __future__ import annotations
from importlib import import_module

from nsa.algebra import (
    DEFAULT_LATTICE, BitpackedStateVector, ConservationLaw, ProductLattice,
    ProductStateVector, RAGMetadataIngressEncoder, StateLabel, StateLattice,
    bitpack_states, build_label_attention_mask, build_level_attention_mask, unpack_states,
)
from nsa.backends import BackendError, CallableBackend, EchoBackend, OllamaBackend
from nsa.cce import (
    CCEStatus, CheckpointEnvelope, CognitiveInputEvent, CognitiveInputQueue,
    ContinuousCognitiveEngine, StateCheckpointStore, CognitiveEvent, EventKind,
    CognitiveTrajectory, TrajectoryRecord, TrajectoryExample, TrajectoryLearner,
    CognitiveTransaction, CognitiveTransactionEngine, AsyncCognitiveTransactionEngine,
    AsyncExecutionHook, CanonicalCCERuntime, TickInput, CognitiveCycle, CognitiveLoop,
    default_prediction_error, AsyncCognitiveCycle, AsyncCognitiveLoop, CognitiveCycleResult,
    CognitiveOrchestrator, AsyncCognitiveCycleResult, AsyncCognitiveOrchestrator, AsyncEffect,
    TrajectoryJournal, record_to_dict, CallableEffect, EffectReceipt, TwoPhaseExecutor, ConcurrentTransitionError, PendingIntakeError,
)
from nsa.core.state import CanonicalState, CognitiveChannels, CognitiveStateUpdate, GoalState, HardState, ProvenanceState, SemanticState, SoftState, StateKind, StateTransition
from nsa.core.transition import TransitionProposal, TransitionReceipt, TransitionValidator, state_digest, proposal_digest
from nsa.core.capabilities import CapabilityAuthority, CapabilityToken, TrustThermodynamicsVector, TrustTier
from nsa.core.capability_constraints import CapabilityConstraintEvaluator, ConstraintContext, ConstraintDecision
from nsa.core.state_codec import SCHEMA_VERSION, decode_state, dumps_state, encode_state, round_trip
from nsa.cognition import (
    ActionCandidate, ActionSelector, BeliefUpdater, InformationGainModel, PredictionError,
    Predictor, Prediction, DeliberationDecision, InformationNeed, InformationSeekingPlanner,
    UncertaintyDrivenDeliberator, CognitiveContext, CognitiveModel, CognitiveProposal,
    InformationNeedProposal, ToolRegistry, ToolSpec,
)
from nsa.decision import Decision, SecurityDecision
from nsa.enforcement import EvaluationContext, KeywordClassifier, PolicyClassifier, PolicyEngine
from nsa.policy import NSAPolicy, PolicyCompiler, PolicyRule

try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    __version__ = _pkg_version("neural-state-architecture")
except PackageNotFoundError:  # running from a source checkout that is not installed
    __version__ = "0.8.0"

_LAZY = {
    "NSA": ("nsa.agent", "NSA"), "NSARuntime": ("nsa.agent", "NSARuntime"),
    "AgentResult": ("nsa.agent", "AgentResult"), "RuntimeConfig": ("nsa.agent", "RuntimeConfig"),
    "ModelBackend": ("nsa.agent", "ModelBackend"),
    "DecisionQuestion": ("nsa.cognition.system_one_runtime", "DecisionQuestion"),
    "SystemOneDecision": ("nsa.cognition.system_one_runtime", "SystemOneDecision"),
    "SystemOneTick": ("nsa.cognition.system_one_runtime", "SystemOneTick"),
    "SystemOneController": ("nsa.cognition.system_one_runtime", "SystemOneController"),
    "DeterministicSystemOneBackend": ("nsa.cognition.system_one_runtime", "DeterministicSystemOneBackend"),
    "CallableSystemOneBackend": ("nsa.cognition.system_one_runtime", "CallableSystemOneBackend"),
    "SystemOneBackend": ("nsa.cognition.system_one_runtime", "SystemOneBackend"),
    "FrozenCausalLMLogitBackend": ("nsa.cognition.system_one_hf", "FrozenCausalLMLogitBackend"),
    "StateAwareAttention": ("nsa.attention", "StateAwareAttention"),
    "FusedStateAwareAttention": ("nsa.fused_attention", "FusedStateAwareAttention"),
    "NSAConfig": ("nsa.hf_integration", "NSAConfig"), "NSAForCausalLM": ("nsa.hf_integration", "NSAForCausalLM"),
    "retrofit_hf_attention": ("nsa.hf_integration", "retrofit_hf_attention"),
    "retrofit_llama_attention": ("nsa.hf_integration", "retrofit_llama_attention"),
    "NSAKVCache": ("nsa.kv_cache", "NSAKVCache"), "NSALoRALinear": ("nsa.lora", "NSALoRALinear"),
    "NSALoRAAttention": ("nsa.lora", "NSALoRAAttention"), "apply_nsa_lora_retrofit": ("nsa.lora", "apply_nsa_lora_retrofit"),
    "NSAMaskInjector": ("nsa.mask_injector", "NSAMaskInjector"), "NSALoss": ("nsa.objectives", "NSALoss"),
    "SemanticLoss": ("nsa.objectives", "SemanticLoss"), "StateConstraintLoss": ("nsa.objectives", "StateConstraintLoss"),
    "NSATransformerBlock": ("nsa.layers", "NSATransformerBlock"), "NSATransformer": ("nsa.layers", "NSATransformer"),
    "NSACausalLM": ("nsa.layers", "NSACausalLM"), "ResidualTaintTracker": ("nsa.residual_taint", "ResidualTaintTracker"),
    "join_levels": ("nsa.residual_taint", "join_levels"), "meet_levels": ("nsa.residual_taint", "meet_levels"),
    "NSAGenerator": ("nsa.verifier", "NSAGenerator"),
    "SelectiveStorageTransformersBackend": ("nsa.runtime.inference.resident_transformers", "SelectiveStorageTransformersBackend"),
    "SubstrateTransformersBackend": ("nsa.runtime.inference.resident_moe", "SubstrateTransformersBackend"),
    "SecurityAutomaton": ("nsa.verifier", "SecurityAutomaton"),
    "generate_with_auditor": ("nsa.verifier", "generate_with_auditor"),
    "ZeroShotSemanticClassifier": ("nsa.semantic_classifier", "ZeroShotSemanticClassifier"),
    "HybridClassifier": ("nsa.semantic_classifier", "HybridClassifier"),
    "UnifiedCognitiveRuntime": ("nsa.runtime.unified_runtime", "UnifiedCognitiveRuntime"),
    "GovernedCognitiveRuntime": ("nsa.runtime.governed_cognitive", "GovernedCognitiveRuntime"),
    "ActionChoiceModel": ("nsa.cognition.model", "ActionChoiceModel"),
    "PersistentCognitionRunner": ("nsa.runtime.persistent_cognition", "PersistentCognitionRunner"),
    "PersistentGoal": ("nsa.runtime.persistent_cognition", "PersistentGoal"),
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
    "CognitiveRuntimeState": ("nsa.runtime.unified_runtime", "CognitiveRuntimeState"),
    "CognitiveRuntimeStep": ("nsa.runtime.unified_runtime", "CognitiveRuntimeStep"),
    "PredictionCalibration": ("nsa.runtime.unified_runtime", "PredictionCalibration"),
    "CognitiveFocus": ("nsa.runtime.focus", "CognitiveFocus"),
    "MemoryRetriever": ("nsa.runtime.retrieval", "MemoryRetriever"),
    "AnswerInResults": ("nsa.runtime.grounding", "AnswerInResults"),
    "render_context": ("nsa.runtime.prompt_context", "render_context"),
    "COPIED_ANSWER": ("nsa.runtime.prompt_context", "COPIED_ANSWER"),
    "COPIED_LINE": ("nsa.runtime.prompt_context", "COPIED_LINE"),
    "ask_from_line": ("nsa.runtime.line_check", "ask_from_line"),
    "InformationSeeker": ("nsa.runtime.seeking", "InformationSeeker"),
    "TransformersEmbedder": ("nsa.runtime.embedders", "TransformersEmbedder"),
    "ActionAuthorizer": ("nsa.runtime.unified_runtime", "ActionAuthorizer"),
    "ActionExecutor": ("nsa.runtime.unified_runtime", "ActionExecutor"),
    "DenyActions": ("nsa.runtime.unified_runtime", "DenyActions"),
    "RuntimeSelfModel": ("nsa.runtime.unified_runtime", "RuntimeSelfModel"),
    "IntegratedCognitiveRuntime": ("nsa.runtime.integrated_runtime", "IntegratedCognitiveRuntime"),
    "IntegratedRuntimeRevision": ("nsa.runtime.integrated_runtime", "IntegratedRuntimeRevision"),
    "IntegratedRuntimeSnapshot": ("nsa.runtime.integrated_runtime", "IntegratedRuntimeSnapshot"),
    "IntegratedCognitiveStep": ("nsa.runtime.integrated_runtime", "IntegratedCognitiveStep"),
    "GeometricCognitiveSubstrate": ("nsa.cognition.geometry", "GeometricCognitiveSubstrate"),
    "GeometricMatch": ("nsa.cognition.geometry", "GeometricMatch"),
    "GeometricPoint": ("nsa.cognition.geometry", "GeometricPoint"),
    "GeometricTrajectory": ("nsa.cognition.geometry", "GeometricTrajectory"),
    "IntegratedObservation": ("nsa.runtime.integrated_runtime", "IntegratedObservation"),
    "CanonicalCognitiveFeedback": ("nsa.runtime.canonical_feedback", "CanonicalCognitiveFeedback"),
    "CanonicalCognitiveSnapshot": ("nsa.runtime.canonical_feedback", "CanonicalCognitiveSnapshot"),
    "CanonicalFeedbackResult": ("nsa.runtime.canonical_feedback", "CanonicalFeedbackResult"),
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None: raise AttributeError(name)
    value = getattr(import_module(target[0]), target[1])
    globals()[name] = value
    return value


__all__ = sorted(set([
    "GovernedCognitiveRuntime", "PersistentCognitionRunner", "PersistentGoal",
    "CanonicalCognitiveFeedback", "CanonicalCognitiveSnapshot", "CanonicalFeedbackResult",
    "ActionChoiceModel",
    "NSA", "NSARuntime", "AgentResult", "RuntimeConfig", "ModelBackend",
    "DecisionQuestion", "SystemOneDecision", "SystemOneTick", "SystemOneController",
    "DeterministicSystemOneBackend", "CallableSystemOneBackend", "SystemOneBackend", "FrozenCausalLMLogitBackend",
    "OllamaBackend", "EchoBackend", "CallableBackend", "BackendError",
    "CCEStatus", "ContinuousCognitiveEngine", "CheckpointEnvelope", "StateCheckpointStore", "CognitiveInputEvent", "CognitiveInputQueue",
    "CognitiveEvent", "EventKind", "CognitiveTrajectory", "TrajectoryRecord", "TrajectoryExample", "TrajectoryLearner",
    "CognitiveTransaction", "CognitiveTransactionEngine", "AsyncCognitiveTransactionEngine", "AsyncExecutionHook", "CanonicalCCERuntime", "ConcurrentTransitionError", "PendingIntakeError", "TickInput",
    "CognitiveCycle", "CognitiveLoop", "default_prediction_error", "AsyncCognitiveCycle", "AsyncCognitiveLoop", "CognitiveCycleResult", "CognitiveOrchestrator",
    "AsyncCognitiveCycleResult", "AsyncCognitiveOrchestrator", "AsyncEffect", "TrajectoryJournal", "record_to_dict", "CallableEffect", "EffectReceipt", "TwoPhaseExecutor",
    "CanonicalState", "CognitiveChannels", "CognitiveStateUpdate", "SemanticState", "HardState", "SoftState", "ProvenanceState", "GoalState", "StateTransition", "StateKind",
    "TransitionProposal", "TransitionReceipt", "TransitionValidator", "state_digest", "proposal_digest", "CapabilityAuthority", "CapabilityToken",
    "TrustThermodynamicsVector", "TrustTier", "CapabilityConstraintEvaluator", "ConstraintContext", "ConstraintDecision", "SCHEMA_VERSION", "decode_state",
    "dumps_state", "encode_state", "round_trip", "ActionCandidate", "ActionSelector", "BeliefUpdater", "InformationGainModel", "PredictionError", "Predictor",
    "Prediction", "DeliberationDecision", "InformationNeed", "InformationSeekingPlanner", "UncertaintyDrivenDeliberator", "CognitiveContext", "CognitiveModel",
    "CognitiveProposal", "InformationNeedProposal", "ToolRegistry", "ToolSpec", "Decision", "SecurityDecision", "NSAPolicy", "PolicyRule", "PolicyCompiler",
    "PolicyEngine", "PolicyClassifier", "KeywordClassifier", "EvaluationContext",
    "UnifiedCognitiveRuntime", "AdaptiveDepthAllocator", "AllocationInputs", "CognitiveAllocator", "ConfidenceAllocator", "answer_probability", "DecisionRecord", "Depth", "FixedDepthAllocator", "StrategyPerformance", "CognitiveFocus", "MemoryRetriever", "AnswerInResults", "render_context", "COPIED_ANSWER", "COPIED_LINE", "ask_from_line", "InformationSeeker", "TransformersEmbedder", "CognitiveRuntimeState", "CognitiveRuntimeStep", "PredictionCalibration",
    "ActionAuthorizer", "ActionExecutor", "DenyActions", "RuntimeSelfModel",
    "IntegratedCognitiveRuntime", "IntegratedCognitiveStep", "IntegratedObservation", "StateLabel", "StateLattice", "ConservationLaw", "DEFAULT_LATTICE",
    "ProductStateVector", "ProductLattice", "BitpackedStateVector", "RAGMetadataIngressEncoder", "build_label_attention_mask", "build_level_attention_mask",
    "bitpack_states", "unpack_states",
] + list(_LAZY)))
