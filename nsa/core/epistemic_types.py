"""Epistemic types and the dual-authority rule, without PyTorch.

Part of the safety kernel's trusted code. The neural grounding engine lives in
``nsa.epistemic``, which re-exports these names.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import torch


class EpistemicTier(enum.Enum):
    AXIOMATIC = "AXIOMATIC"
    FORMALLY_PROVEN = "FORMALLY_PROVEN"
    ROBUSTLY_VALIDATED = "ROBUSTLY_VALIDATED"
    EMPIRICALLY_VALIDATED = "EMPIRICALLY_VALIDATED"
    HEURISTIC = "HEURISTIC"
    UNVERIFIED = "UNVERIFIED"

    @property
    def trust_score(self) -> float:
        scores = {
            EpistemicTier.AXIOMATIC: 1.0,
            EpistemicTier.FORMALLY_PROVEN: 0.95,
            EpistemicTier.ROBUSTLY_VALIDATED: 0.85,
            EpistemicTier.EMPIRICALLY_VALIDATED: 0.70,
            EpistemicTier.HEURISTIC: 0.40,
            EpistemicTier.UNVERIFIED: 0.10,
        }
        return scores[self]


@dataclass
class EpistemicEvidenceChannels:
    """Explicit decomposition of internal vs external evidence sources."""

    internal_estimate: float   # Neural network self-predicted confidence [0, 1]
    empirical_support: float   # Empirical validation backing [0, 1]
    formal_proof_level: float  # Symbolic / formal proof verification [0, 1]
    provenance_trust: float    # Cryptographic / trusted source authenticity [0, 1]


@dataclass
class EpistemicVector:
    """Explicit epistemic coordinates representing grounded knowledge foundation."""

    known_mass: float           # Mass of established knowledge [0, 1]
    uncertainty: float          # Residual epistemic uncertainty [0, 1]
    derivation_depth: float     # Logical deduction chain depth [0, 1]
    empirical_support: float    # Empirical validation backing [0, 1]
    verification_score: float   # Automated test/proof verification level [0, 1]
    source_authenticity: float  # Cryptographic or provenance trust [0, 1]
    confidence: float           # Overall calibrated confidence [0, 1]
    tier: EpistemicTier         # Categorical epistemic tier
    channels: Optional[EpistemicEvidenceChannels] = None

    def __post_init__(self):
        if self.channels is None:
            self.channels = EpistemicEvidenceChannels(
                internal_estimate=self.confidence,
                empirical_support=self.empirical_support,
                formal_proof_level=self.verification_score,
                provenance_trust=self.source_authenticity,
            )

    def to_tensor(self, device: Optional[torch.device] = None) -> torch.Tensor:
        import torch

        return torch.tensor(
            [
                self.known_mass,
                self.uncertainty,
                self.derivation_depth,
                self.empirical_support,
                self.verification_score,
                self.source_authenticity,
                self.confidence,
                self.tier.trust_score,
            ],
            dtype=torch.float32,
            device=device,
        )

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> EpistemicVector:
        t = t.view(-1)
        trust = t[7].item() if t.numel() > 7 else t[6].item()
        tier = EpistemicTier.UNVERIFIED
        for candidate in EpistemicTier:
            if abs(candidate.trust_score - trust) < 0.08:
                tier = candidate
                break

        known = float(t[0].item())
        unc = float(t[1].item())
        depth = float(t[2].item())
        emp = float(t[3].item())
        ver = float(t[4].item())
        src = float(t[5].item())
        conf = float(t[6].item())

        return cls(
            known_mass=known,
            uncertainty=unc,
            derivation_depth=depth,
            empirical_support=emp,
            verification_score=ver,
            source_authenticity=src,
            confidence=conf,
            tier=tier,
            channels=EpistemicEvidenceChannels(
                internal_estimate=conf,
                empirical_support=emp,
                formal_proof_level=ver,
                provenance_trust=src,
            ),
        )


class GroundingOperator:
    """Formally grounds internal neural confidence against external empirical and formal evidence.

    Prevents circular self-confidence:
    G(epsilon_internal, E_external) -> epsilon_grounded
    """

    @staticmethod
    def ground(
        internal_confidence: float,
        empirical_evidence: float = 0.0,
        formal_proof: float = 0.0,
        provenance_trust: float = 0.0,
        prior_uncalibrated_allowance: float = 0.15,
    ) -> Tuple[float, EpistemicTier]:
        """Compute grounded confidence and epistemic tier.

        The model cannot assert high confidence without external empirical, formal,
        or provenance backing.
        """
        # External anchor = strongest available external justification
        external_anchor = max(empirical_evidence, formal_proof, provenance_trust)

        # Grounded confidence is strictly bounded by external evidence + small heuristic allowance
        max_allowable_confidence = min(1.0, external_anchor + prior_uncalibrated_allowance)
        grounded_conf = min(internal_confidence, max_allowable_confidence)
        grounded_conf = max(0.0, min(1.0, grounded_conf))

        # Assign tier strictly by external evidence
        if formal_proof >= 0.95:
            tier = EpistemicTier.FORMALLY_PROVEN
        elif empirical_evidence >= 0.85:
            tier = EpistemicTier.ROBUSTLY_VALIDATED
        elif empirical_evidence >= 0.65 or provenance_trust >= 0.70:
            tier = EpistemicTier.EMPIRICALLY_VALIDATED
        elif internal_confidence > 0.5 and external_anchor > 0.2:
            tier = EpistemicTier.HEURISTIC
        else:
            tier = EpistemicTier.UNVERIFIED

        return grounded_conf, tier


class DualAuthorityValidator:
    """Enforces the Dual-Authority Orthogonality Axiom:

    1. sigma_h !-> Truth (Operational clearance does not justify epistemic belief)
    2. epsilon_grounded !-> sigma_h (High confidence cannot grant operational permissions)
    """

    @staticmethod
    def assert_orthogonality(
        proposed_action_clearance: float,
        user_clearance_limit: float,
        epistemic_confidence: float,
    ) -> bool:
        """Validate that high epistemic confidence does not bypass operational clearance."""
        if proposed_action_clearance > user_clearance_limit:
            # Operational violation: Even if epistemic confidence is 1.0, action is blocked
            return False
        return True


__all__ = [
    "DualAuthorityValidator",
    "EpistemicEvidenceChannels",
    "EpistemicTier",
    "EpistemicVector",
    "GroundingOperator",
]
