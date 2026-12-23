"""Tests for the canonical NSA typed state model."""

import pytest

from nsa.core import (
    CanonicalState,
    CognitiveStateUpdate,
    GoalState,
    HardState,
    ProvenanceState,
    SemanticState,
    SoftState,
    StateTransition,
    encode_state,
    decode_state,
    migrate_state_payload,
)
from nsa.algebra import ConfidentialityLabel, IntegrityLabel
from nsa.core.transition import state_digest


def make_state() -> CanonicalState:
    return CanonicalState(
        semantic=SemanticState("latent"),
        hard=HardState(
            confidentiality=ConfidentialityLabel.CONFIDENTIAL,
            integrity=IntegrityLabel.TRUSTED,
            authorizations=frozenset({"read:db"}),
            license_tier=2,
        ),
        soft=SoftState(uncertainty=0.2, risk=0.1, confidence=0.8),
        provenance=ProvenanceState(sources=("sensor-a",), evidence_ids=("e1",)),
        goals=GoalState(goals=("answer",), active_goal="answer"),
    )


def test_canonical_state_preserves_product_components():
    state = make_state()
    assert state.semantic.value == "latent"
    assert state.hard.confidentiality is ConfidentialityLabel.CONFIDENTIAL
    assert state.hard.has_permission("read:db")
    assert state.soft.confidence == 0.8
    assert state.provenance.sources == ("sensor-a",)
    assert state.goals.active_goal == "answer"


def test_semantic_update_cannot_change_hard_state():
    state = make_state()
    updated = state.with_semantic("new-latent")
    assert updated.semantic.value == "new-latent"
    assert updated.hard == state.hard


def test_soft_observation_cannot_change_hard_state():
    state = make_state()
    updated = state.observe(uncertainty=0.9, risk=0.7, confidence=0.2)
    assert updated.soft.uncertainty == 0.9
    assert updated.soft.risk == 0.7
    assert updated.hard == state.hard


def test_unauthorized_hard_transition_is_rejected():
    state = make_state()
    target = HardState(
        confidentiality=ConfidentialityLabel.PUBLIC,
        integrity=IntegrityLabel.TRUSTED,
        authorizations=state.hard.authorizations,
        license_tier=state.hard.license_tier,
    )
    with pytest.raises(PermissionError):
        state.transition(StateTransition(source=state.hard, target=target))


def test_authorized_hard_transition_requires_explicit_capability_id():
    state = make_state()
    target = HardState(confidentiality=ConfidentialityLabel.PUBLIC)
    transition = StateTransition(source=state.hard, target=target)

    with pytest.raises(ValueError):
        transition.authorize("")

    authorized = transition.authorize("cap-123", reason="approved declassification")
    updated = state.transition(authorized)
    assert updated.hard == target
    assert updated.step == state.step + 1


def test_transition_source_must_match_current_state():
    state = make_state()
    other_source = HardState(confidentiality=ConfidentialityLabel.PRIVATE)
    target = HardState(confidentiality=ConfidentialityLabel.SYSTEM)
    transition = StateTransition(
        source=other_source,
        target=target,
        authorized=True,
        capability_id="cap-123",
    )
    with pytest.raises(ValueError):
        state.transition(transition)


def test_soft_state_bounds_are_enforced():
    with pytest.raises(ValueError):
        SoftState(confidence=1.1)
    with pytest.raises(ValueError):
        SoftState(risk=-0.1)


def test_goal_state_is_not_authority():
    state = make_state()
    updated = state.with_goal(GoalState(goals=("different",), active_goal="different"))
    assert updated.goals.active_goal == "different"
    assert updated.hard == state.hard


def test_provenance_is_append_only_by_default():
    provenance = ProvenanceState(sources=("a",))
    updated = provenance.extend(source="b", transformation="model-x", evidence_id="e2")
    assert updated.sources == ("a", "b")
    assert updated.transformations == ("model-x",)
    assert updated.evidence_ids == ("e2",)


def test_join_is_conservative_for_hard_state():
    left = HardState(
        confidentiality=ConfidentialityLabel.PUBLIC,
        integrity=IntegrityLabel.TRUSTED,
        authorizations=frozenset({"a"}),
        license_tier=1,
    )
    right = HardState(
        confidentiality=ConfidentialityLabel.PRIVATE,
        integrity=IntegrityLabel.UNTRUSTED,
        authorizations=frozenset({"b"}),
        license_tier=3,
    )
    joined = left.join(right)
    assert joined.confidentiality is ConfidentialityLabel.PRIVATE
    assert joined.integrity is IntegrityLabel.UNTRUSTED
    assert joined.authorizations == frozenset({"a", "b"})
    assert joined.license_tier == 3


def test_cognitive_channels_are_canonical_soft_state_and_preserve_authority():
    state = make_state()
    updated = state.with_cognitive(CognitiveStateUpdate(
        working=(0.1, 0.2, 0.3),
        self_state=(0.0, 0.1, 0.2),
        goal=(0.3, 0.2, 0.1),
        uncertainty=0.4,
        elapsed_seconds=0.25,
        source="unit-test",
    ))
    assert updated.step == state.step + 1
    assert updated.cognitive.working == (0.1, 0.2, 0.3)
    assert updated.cognitive.update_count == 1
    assert updated.cognitive.elapsed_seconds == 0.25
    assert updated.hard == state.hard
    assert updated.soft == state.soft
    assert state_digest(updated) != state_digest(state)


def test_cognitive_channels_initialize_missing_vectors_and_validate_dimensions():
    state = CanonicalState().with_cognitive(CognitiveStateUpdate(working=(1.0, 2.0)))
    assert state.cognitive.working == (1.0, 2.0)
    assert state.cognitive.self_state == (0.0, 0.0)
    assert state.cognitive.goal == (0.0, 0.0)
    with pytest.raises(ValueError, match="dimension"):
        state.with_cognitive(CognitiveStateUpdate(goal=(1.0,)))
    with pytest.raises(ValueError, match="finite"):
        CognitiveStateUpdate(working=(float("nan"),))
    with pytest.raises(ValueError, match="uncertainty"):
        CognitiveStateUpdate(uncertainty=1.1)


def test_cognitive_state_update_is_a_validated_canonical_transaction():
    from nsa.core import TransitionProposal, TransitionValidator

    state = CanonicalState()
    proposal = TransitionProposal(
        action_id="sensory-feedback",
        cognitive_update=CognitiveStateUpdate(
            working=(0.2, 0.4), uncertainty=0.3, elapsed_seconds=0.1,
            source="sensory:camera",
        ),
        provenance_source="sensory:camera",
    )
    updated, receipt = TransitionValidator().apply(state, proposal)
    assert receipt.committed
    assert updated.step == 1
    assert updated.cognitive.working == (0.2, 0.4)
    assert updated.cognitive.self_state == (0.0, 0.0)
    assert updated.cognitive.goal == (0.0, 0.0)
    assert updated.cognitive.update_count == 1
    assert updated.hard == state.hard


def test_cognitive_channels_round_trip_and_legacy_schema_migration():
    from nsa.core.state import CognitiveStateUpdate
    from nsa.core.state_codec import PREVIOUS_SCHEMA_VERSION, SCHEMA_VERSION

    state = CanonicalState().with_cognitive(CognitiveStateUpdate(
        working=(0.2, 0.4), self_state=(0.1, 0.3), goal=(0.5, 0.7),
        uncertainty=0.35, elapsed_seconds=1.25, source="codec-test",
    ))
    encoded = encode_state(state)
    assert encoded["schema_version"] == SCHEMA_VERSION
    restored = decode_state(encoded)
    assert restored == state

    legacy = encode_state(CanonicalState())
    legacy["schema_version"] = PREVIOUS_SCHEMA_VERSION
    legacy["format_revision"] = 2
    legacy["state"].pop("cognitive")
    migrated = migrate_state_payload(legacy)
    assert migrated["schema_version"] == SCHEMA_VERSION
    assert decode_state(migrated).cognitive.update_count == 0


def test_stale_cognitive_update_is_rejected_by_canonical_validator():
    from nsa.core import TransitionProposal, TransitionValidator

    state = CanonicalState().with_cognitive(CognitiveStateUpdate(
        working=(0.1, 0.2), expected_step=0,
    ))
    stale = TransitionProposal(
        action_id="stale",
        cognitive_update=CognitiveStateUpdate(working=(0.9, 0.9), expected_step=0),
        provenance_source="runtime",
    )
    unchanged, receipt = TransitionValidator().apply(state, stale)
    assert not receipt.committed
    assert "stale cognitive update" in receipt.reason
    assert unchanged == state


def test_canonical_state_and_transition_keep_legacy_positional_field_order():
    state = CanonicalState(
        SemanticState("legacy"), HardState(), SoftState(), ProvenanceState(),
        GoalState(), 7,
    )
    assert state.step == 7
    assert state.cognitive.dimension == 0

    from nsa.core import TransitionProposal
    proposal = TransitionProposal("legacy", "reason", "semantic", {"confidence": 0.5})
    assert proposal.soft_updates == {"confidence": 0.5}
    assert proposal.cognitive_update is None
