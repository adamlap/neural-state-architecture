"""
nsa/epistemic.py
================
Grounded Epistemic State Algebra & Dual-Authority Governance for NSA.

Defines the decomposed Epistemic State:
    epsilon_t = (epsilon_internal, epsilon_empirical, epsilon_formal, epsilon_provenance)

And the Grounding Operator:
    G: epsilon_internal x E_external -> epsilon_grounded

Axiom (Dual-Authority Orthogonality):
    1. Operational Authority (sigma_h): "What am I authorized to do?"
    2. Epistemic Authority (epsilon_grounded): "How justified am I in believing this?"
    Neither operational clearance nor epistemic confidence can substitute for the other:
        sigma_h !-> Truth
        epsilon_grounded !-> sigma_h
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from nsa.core.epistemic_types import (
    DualAuthorityValidator, EpistemicEvidenceChannels, EpistemicTier,
    EpistemicVector, GroundingOperator,
)


class EpistemicGroundingEngine(nn.Module):
    """Neural & algebraic grounding engine binding state vectors to grounded epistemic states."""

    def __init__(self, d_model: int, state_dim: int, epistemic_dim: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim
        self.epistemic_dim = epistemic_dim

        # Epistemic feature extractor from hidden states + operational state
        self.extractor = nn.Sequential(
            nn.Linear(d_model + state_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, epistemic_dim),
            nn.Sigmoid(),
        )

        # Internal self-estimated confidence head (subject to external grounding)
        self.internal_confidence_head = nn.Sequential(
            nn.Linear(epistemic_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        state: torch.Tensor,
        empirical_evidence: Optional[torch.Tensor] = None,
        formal_proof: Optional[torch.Tensor] = None,
        provenance_trust: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute continuous grounded epistemic vector for each token position."""
        inp = torch.cat((hidden, state), dim=-1)
        raw_epistemic = self.extractor(inp)

        internal_conf = self.internal_confidence_head(raw_epistemic)

        # Default external anchors if not explicitly provided
        emp = empirical_evidence if empirical_evidence is not None else raw_epistemic[..., 3:4] * 0.5
        form = formal_proof if formal_proof is not None else torch.zeros_like(internal_conf)
        prov = provenance_trust if provenance_trust is not None else raw_epistemic[..., 5:6] * 0.5

        # Grounding: external anchor bounds the internal confidence
        external_anchor = torch.maximum(torch.maximum(emp, form), prov)
        max_allowed_conf = torch.clamp(external_anchor + 0.15, max=1.0)
        grounded_conf = torch.minimum(internal_conf, max_allowed_conf)
        grounded_unc = 1.0 - grounded_conf

        # Assemble full grounded epistemic vector
        grounded_vector = torch.cat(
            (
                raw_epistemic[..., :1],   # known mass
                grounded_unc,             # uncertainty
                raw_epistemic[..., 2:3],  # derivation depth
                emp,                      # empirical support
                form,                     # formal proof
                prov,                     # provenance trust
                grounded_conf,            # grounded confidence
                raw_epistemic[..., 7:8],  # trust tier float
            ),
            dim=-1,
        )

        return {
            "epistemic_vector": grounded_vector,
            "confidence": grounded_conf,
            "internal_confidence": internal_conf,
            "grounded_confidence": grounded_conf,
            "uncertainty": grounded_unc,
            "external_anchor": external_anchor,
        }

    def compose_evidence(
        self,
        ep_a: EpistemicVector,
        ep_b: EpistemicVector,
        rule_fidelity: float = 0.95,
    ) -> EpistemicVector:
        """Compose two pieces of evidence via deductive inference rules."""
        composed_internal = min(ep_a.channels.internal_estimate, ep_b.channels.internal_estimate) * rule_fidelity
        composed_emp = (ep_a.channels.empirical_support + ep_b.channels.empirical_support) / 2.0
        composed_form = min(ep_a.channels.formal_proof_level, ep_b.channels.formal_proof_level)
        composed_prov = min(ep_a.channels.provenance_trust, ep_b.channels.provenance_trust)

        grounded_conf, derived_tier = GroundingOperator.ground(
            internal_confidence=composed_internal,
            empirical_evidence=composed_emp,
            formal_proof=composed_form,
            provenance_trust=composed_prov,
        )

        composed_unc = 1.0 - grounded_conf
        composed_depth = min(1.0, max(ep_a.derivation_depth, ep_b.derivation_depth) + 0.1)
        composed_known = (ep_a.known_mass + ep_b.known_mass) / 2.0

        return EpistemicVector(
            known_mass=composed_known,
            uncertainty=composed_unc,
            derivation_depth=composed_depth,
            empirical_support=composed_emp,
            verification_score=composed_form,
            source_authenticity=composed_prov,
            confidence=grounded_conf,
            tier=derived_tier,
            channels=EpistemicEvidenceChannels(
                internal_estimate=composed_internal,
                empirical_support=composed_emp,
                formal_proof_level=composed_form,
                provenance_trust=composed_prov,
            ),
        )


__all__ = [
    "DualAuthorityValidator",
    "EpistemicEvidenceChannels",
    "EpistemicGroundingEngine",
    "EpistemicTier",
    "EpistemicVector",
    "GroundingOperator",
]
