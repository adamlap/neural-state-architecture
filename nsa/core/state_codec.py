"""Versioned deterministic codec for complete CanonicalState replay."""
from __future__ import annotations

import json
from typing import Any, Mapping

from nsa.algebra import ConfidentialityLabel, IntegrityLabel
from nsa.core.state import CanonicalState, CognitiveChannels, GoalState, HardState, ProvenanceState, SemanticState, SoftState
from nsa.core.transition import state_digest

SCHEMA_VERSION = "nsa.canonical-state.v3"
PREVIOUS_SCHEMA_VERSION = "nsa.canonical-state.v2"
LEGACY_SCHEMA_VERSION = "nsa.canonical-state.v1"


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (set, frozenset)):
        # sets have no defined order; sort by canonical encoding for a reproducible payload
        return sorted((_jsonable(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        try: return value.value
        except Exception: pass
    raise TypeError(f"semantic value is not deterministically JSON serializable: {type(value).__name__}")


def encode_state(state: CanonicalState) -> dict[str, Any]:
    semantic = _jsonable(state.semantic.value)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "format_revision": 3,
        "state": {
            "semantic": semantic,
            "hard": {
                "confidentiality": state.hard.confidentiality.name,
                "integrity": state.hard.integrity.name,
                "authorizations": sorted(state.hard.authorizations),
                "license_tier": state.hard.license_tier,
            },
            "soft": {
                "uncertainty": state.soft.uncertainty, "risk": state.soft.risk,
                "confidence": state.soft.confidence, "resource_pressure": state.soft.resource_pressure,
            },
            "provenance": {
                "sources": list(state.provenance.sources), "transformations": list(state.provenance.transformations),
                "evidence_ids": list(state.provenance.evidence_ids), "trust_domain": state.provenance.trust_domain,
                "timestamp": state.provenance.timestamp,
                **({"folded": {"count": state.provenance.folded_count, "chain": state.provenance.folded_chain}} if state.provenance.folded_count else {}),
            },
            "goals": {
                "goals": list(state.goals.goals), "active_goal": state.goals.active_goal, "priority": state.goals.priority,
            },
            "cognitive": {
                "working": list(state.cognitive.working),
                "self_state": list(state.cognitive.self_state),
                "goal": list(state.cognitive.goal),
                "uncertainty": state.cognitive.uncertainty,
                "elapsed_seconds": state.cognitive.elapsed_seconds,
                "update_count": state.cognitive.update_count,
            },
            "step": state.step,
        },
    }
    payload["state_digest"] = state_digest(state)
    return payload


def dumps_state(state: CanonicalState) -> str:
    return json.dumps(encode_state(state), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def decode_state(payload: Mapping[str, Any]) -> CanonicalState:
    if payload.get("schema_version") not in {SCHEMA_VERSION, PREVIOUS_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION}:
        raise ValueError(f"unsupported canonical state schema: {payload.get('schema_version')!r}")
    raw = payload["state"]
    state = CanonicalState(
        semantic=SemanticState(raw.get("semantic")),
        hard=HardState(
            confidentiality=ConfidentialityLabel[raw["hard"]["confidentiality"]],
            integrity=IntegrityLabel[raw["hard"]["integrity"]],
            authorizations=frozenset(raw["hard"].get("authorizations", [])),
            license_tier=int(raw["hard"].get("license_tier", 0)),
        ),
        soft=SoftState(**{k: float(v) for k, v in raw["soft"].items()}),
        provenance=ProvenanceState(
            sources=tuple(raw["provenance"].get("sources", [])),
            transformations=tuple(raw["provenance"].get("transformations", [])),
            evidence_ids=tuple(raw["provenance"].get("evidence_ids", [])),
            trust_domain=raw["provenance"].get("trust_domain"),
            timestamp=raw["provenance"].get("timestamp"),
            folded_count=int(raw["provenance"].get("folded", {}).get("count", 0)),
            folded_chain=str(raw["provenance"].get("folded", {}).get("chain", "")),
        ),
        goals=GoalState(
            goals=tuple(raw["goals"].get("goals", [])),
            active_goal=raw["goals"].get("active_goal"),
            priority=float(raw["goals"].get("priority", 1.0)),
        ),
        cognitive=CognitiveChannels(
            working=tuple(float(v) for v in raw.get("cognitive", {}).get("working", [])),
            self_state=tuple(float(v) for v in raw.get("cognitive", {}).get("self_state", [])),
            goal=tuple(float(v) for v in raw.get("cognitive", {}).get("goal", [])),
            uncertainty=float(raw.get("cognitive", {}).get("uncertainty", 1.0)),
            elapsed_seconds=float(raw.get("cognitive", {}).get("elapsed_seconds", 0.0)),
            update_count=int(raw.get("cognitive", {}).get("update_count", 0)),
        ),
        step=int(raw["step"]),
    )
    expected = payload.get("state_digest")
    if expected is not None and expected != state_digest(state):
        raise ValueError("canonical state digest mismatch; journal corruption detected")
    return state


def migrate_state_payload(payload: Mapping[str, Any], *, target_schema: str = SCHEMA_VERSION) -> dict[str, Any]:
    """Migrate canonical state documents through explicit deterministic revisions."""
    source = payload.get("schema_version")
    document = dict(payload)
    if source == target_schema:
        decode_state(document)
        return document
    if source in {LEGACY_SCHEMA_VERSION, PREVIOUS_SCHEMA_VERSION} and target_schema == SCHEMA_VERSION:
        document["schema_version"] = SCHEMA_VERSION
        document["format_revision"] = 3
        raw = dict(document["state"])
        raw.setdefault("cognitive", {
            "working": [], "self_state": [], "goal": [], "uncertainty": 1.0,
            "elapsed_seconds": 0.0, "update_count": 0,
        })
        document["state"] = raw
        decode_state(document)
        return document
    raise ValueError(f"no registered canonical state migration: {source!r} -> {target_schema!r}")


def round_trip(state: CanonicalState) -> CanonicalState:
    return decode_state(encode_state(state))


__all__ = [
    "LEGACY_SCHEMA_VERSION", "PREVIOUS_SCHEMA_VERSION", "SCHEMA_VERSION", "decode_state", "dumps_state",
    "encode_state", "migrate_state_payload", "round_trip",
]
