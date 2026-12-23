"""Authoritative, auditable cognitive state transitions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from time import time
from typing import Any, Mapping, Optional

from nsa.core.state import CanonicalState, CognitiveStateUpdate, StateTransition


def _canonical_default(value: Any) -> Any:
    """Deterministic fallback for values JSON cannot encode natively.

    Set iteration order depends on the per-process hash seed, so sets are
    serialised in sorted order; otherwise the digest of the same state would
    differ between processes and journal verification would fail after a restart.
    """
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=_stable)
    return str(value)


def _stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=_canonical_default, separators=(",", ":"))


def _canonical_payload(state: CanonicalState) -> dict[str, Any]:
    """Return every canonical channel in a deterministic representation.

    The digest is an integrity boundary, so it must not rely on ``summary()``
    accidentally containing every field. In particular, provenance history
    and goal metadata are part of the canonical state and therefore part of
    its digest.
    """
    payload = {
        "semantic": state.semantic.value,
        "hard": {
            "confidentiality": state.hard.confidentiality.name,
            "integrity": state.hard.integrity.name,
            "authorizations": sorted(state.hard.authorizations),
            "license_tier": state.hard.license_tier,
        },
        "soft": {
            "uncertainty": state.soft.uncertainty,
            "risk": state.soft.risk,
            "confidence": state.soft.confidence,
            "resource_pressure": state.soft.resource_pressure,
        },
        "provenance": {
            "sources": list(state.provenance.sources),
            "transformations": list(state.provenance.transformations),
            "evidence_ids": list(state.provenance.evidence_ids),
            "trust_domain": state.provenance.trust_domain,
            "timestamp": state.provenance.timestamp,
        },
        "goals": {
            "goals": list(state.goals.goals),
            "active_goal": state.goals.active_goal,
            "priority": state.goals.priority,
        },
        "step": state.step,
    }
    if state.provenance.folded_count:                       # absent for never-folded states, keeping their digest byte-identical to the original format
        payload["provenance"]["folded"] = {"count": state.provenance.folded_count, "chain": state.provenance.folded_chain}
    cognitive = state.cognitive
    if cognitive.working or cognitive.self_state or cognitive.goal or cognitive.update_count or cognitive.elapsed_seconds or cognitive.uncertainty != 1.0:
        payload["cognitive"] = {
            "working": list(cognitive.working), "self_state": list(cognitive.self_state),
            "goal": list(cognitive.goal), "uncertainty": cognitive.uncertainty,
            "elapsed_seconds": cognitive.elapsed_seconds, "update_count": cognitive.update_count,
        }
    return payload


def state_digest(state: CanonicalState) -> str:
    """Hash the complete canonical state, including all semantic channels."""
    return sha256(_stable(_canonical_payload(state)).encode("utf-8")).hexdigest()


def proposal_digest(proposal: "TransitionProposal") -> str:
    """Hash a proposal without pretending it is a CanonicalState."""
    payload = {
        "action_id": proposal.action_id,
        "reason": proposal.reason,
        "semantic": proposal.semantic,
        "soft": proposal.soft_updates,
        "hard": proposal.hard_transition,
        "source": proposal.provenance_source,
        "evidence": proposal.evidence_id,
        "metadata": proposal.metadata,
    }
    if proposal.cognitive_update is not None:
        payload["cognitive"] = proposal.cognitive_update
    return sha256(_stable(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TransitionProposal:
    """A proposed state change before policy/kernel validation."""
    action_id: str
    reason: str = ""
    semantic: Any = None
    soft_updates: Mapping[str, float] = None  # type: ignore[assignment]
    hard_transition: Optional[StateTransition] = None
    provenance_source: Optional[str] = None
    evidence_id: Optional[str] = None
    metadata: Mapping[str, Any] = None  # type: ignore[assignment]
    cognitive_update: Optional[CognitiveStateUpdate] = None

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id must be non-empty")
        object.__setattr__(self, "soft_updates", dict(self.soft_updates or {}))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass(frozen=True)
class TransitionReceipt:
    """Immutable receipt linking a proposal, validation and committed state."""
    action_id: str
    source_digest: str
    target_digest: str
    proposal_digest: str
    committed: bool
    reason: str
    timestamp: float
    step: int


class TransitionValidator:
    """Validate and apply proposals without allowing hard-state bypasses."""
    ALLOWED_SOFT = frozenset({"uncertainty", "risk", "confidence", "resource_pressure"})
    # Optional retention window for provenance (ProvenanceState.fold); None keeps the full history. Set by NSARuntime(provenance_window=...).
    provenance_window: Optional[int] = None

    def validate(self, state: CanonicalState, proposal: TransitionProposal) -> tuple[bool, str]:
        unknown = set(proposal.soft_updates) - self.ALLOWED_SOFT
        if unknown:
            return False, f"unknown soft-state fields: {sorted(unknown)}"
        if proposal.cognitive_update is not None:
            if not isinstance(proposal.cognitive_update, CognitiveStateUpdate):
                return False, "cognitive_update must be CognitiveStateUpdate"
            if not proposal.provenance_source and not proposal.evidence_id:
                return False, "cognitive updates require provenance_source or evidence_id"
            current_dimension = state.cognitive.dimension
            if proposal.cognitive_update.expected_step is not None and proposal.cognitive_update.expected_step != state.step:
                return False, "stale cognitive update: canonical state revision changed"
            if proposal.cognitive_update.mode == "delta":
                supplied = [v for v in (proposal.cognitive_update.working_delta, proposal.cognitive_update.goal_delta) if v is not None]
            else:
                supplied = [v for v in (proposal.cognitive_update.working, proposal.cognitive_update.self_state, proposal.cognitive_update.goal) if v is not None]
            if supplied and current_dimension and len(supplied[0]) != current_dimension:
                return False, "cognitive update dimension does not match canonical state"
        if proposal.hard_transition is not None:
            if proposal.hard_transition.source != state.hard:
                return False, "hard transition source does not match current state"
            if not proposal.hard_transition.authorized:
                return False, "hard-state transition is not authorized"
        return True, "validated"

    def apply(self, state: CanonicalState, proposal: TransitionProposal) -> tuple[CanonicalState, TransitionReceipt]:
        ok, reason = self.validate(state, proposal)
        source = state_digest(state)
        digest = proposal_digest(proposal)
        if not ok:
            return state, TransitionReceipt(proposal.action_id, source, source, digest, False, reason, time(), state.step)

        target = state
        if proposal.semantic is not None:
            target = replace(target, semantic=replace(target.semantic, value=proposal.semantic))
        if proposal.soft_updates:
            target = replace(target, soft=replace(target.soft, **proposal.soft_updates))
        if proposal.cognitive_update is not None:
            target = target.with_cognitive(proposal.cognitive_update)
            # The transaction is one canonical step even when several channels update.
            target = replace(target, step=state.step + 1)
        if proposal.provenance_source or proposal.evidence_id:
            target = replace(
                target,
                provenance=target.provenance.extend(
                    source=proposal.provenance_source,
                    evidence_id=proposal.evidence_id,
                ).fold(self.provenance_window),
            )
        if proposal.hard_transition is not None:
            target = replace(target, hard=proposal.hard_transition.target)
        target = replace(target, step=state.step + 1)
        return target, TransitionReceipt(
            proposal.action_id,
            source,
            state_digest(target),
            digest,
            True,
            "committed",
            time(),
            target.step,
        )


__all__ = ["TransitionProposal", "TransitionReceipt", "TransitionValidator", "proposal_digest", "state_digest"]
