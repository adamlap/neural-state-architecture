"""Portable JSON envelope for CCE checkpoints.

The envelope is deliberately limited to PersistentCognitiveState. It does not
claim to checkpoint region predictors, sensor adapters, event queues, or the
assistant's application memory.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from nsa.normative.state import NormativeState
from nsa.runtime.cce_persistent_state import CognitiveStateCheckpoint, PersistentCognitiveState

FORMAT = "nsa.cce-checkpoint"
FORMAT_VERSION = 1


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def checkpoint_to_json(checkpoint: CognitiveStateCheckpoint) -> str:
    """Encode a CCE checkpoint in a deterministic, integrity-checked JSON envelope."""
    payload = {
        "schema_version": checkpoint.schema_version,
        "dimension": checkpoint.dimension,
        "decay": checkpoint.decay,
        "learning_rate": checkpoint.learning_rate,
        "working": checkpoint.working.detach().flatten().tolist(),
        "self_state": checkpoint.self_state.detach().flatten().tolist(),
        "goal": checkpoint.goal.detach().flatten().tolist(),
        "uncertainty": checkpoint.uncertainty,
        "elapsed_seconds": checkpoint.elapsed_seconds,
        "update_count": checkpoint.update_count,
        "normative": checkpoint.normative.to_dict(),
        "memory": [[key, value] for key, value in checkpoint.memory],
    }
    canonical_payload = _canonical_json(payload)
    envelope = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "payload": payload,
        "sha256": hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest(),
    }
    return _canonical_json(envelope)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant is not allowed: {value}")


def checkpoint_from_json(serialized: str) -> CognitiveStateCheckpoint:
    """Decode and integrity-check a CCE checkpoint envelope.

    Compatibility is explicit: unknown envelope versions and unknown/missing
    payload fields are rejected rather than guessed or silently migrated.
    """
    try:
        envelope = json.loads(serialized, parse_constant=_reject_constant)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid CCE checkpoint JSON") from exc

    if not isinstance(envelope, dict) or set(envelope) != {
        "format", "format_version", "payload", "sha256"
    }:
        raise ValueError("invalid CCE checkpoint envelope fields")
    if envelope["format"] != FORMAT:
        raise ValueError("unsupported CCE checkpoint format")
    if envelope["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported CCE checkpoint envelope version: {envelope['format_version']}")

    payload = envelope["payload"]
    expected_fields = {
        "schema_version", "dimension", "decay", "learning_rate", "working",
        "self_state", "goal", "uncertainty", "elapsed_seconds", "update_count",
        "normative", "memory",
    }
    if not isinstance(payload, dict) or set(payload) != expected_fields:
        raise ValueError("invalid CCE checkpoint payload fields")
    actual_digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if not isinstance(envelope["sha256"], str) or actual_digest != envelope["sha256"]:
        raise ValueError("CCE checkpoint integrity check failed")

    try:
        vectors = {}
        for name in ("working", "self_state", "goal"):
            raw = payload[name]
            if not isinstance(raw, list):
                raise ValueError(f"checkpoint {name} must be a JSON array")
            vectors[name] = torch.tensor(raw, dtype=torch.float32)

        raw_memory = payload["memory"]
        if not isinstance(raw_memory, list) or any(
            not isinstance(item, list) or len(item) != 2 for item in raw_memory
        ):
            raise ValueError("checkpoint memory must be an array of [key, value] pairs")

        normative_raw = payload["normative"]
        if not isinstance(normative_raw, dict):
            raise ValueError("checkpoint normative state must be an object")

        checkpoint = CognitiveStateCheckpoint(
            schema_version=payload["schema_version"],
            dimension=payload["dimension"],
            decay=payload["decay"],
            learning_rate=payload["learning_rate"],
            working=vectors["working"],
            self_state=vectors["self_state"],
            goal=vectors["goal"],
            uncertainty=payload["uncertainty"],
            elapsed_seconds=payload["elapsed_seconds"],
            update_count=payload["update_count"],
            normative=NormativeState.from_dict(normative_raw),
            memory=tuple((item[0], item[1]) for item in raw_memory),
        )
        # Reuse the canonical state validator before exposing decoded data.
        validator = PersistentCognitiveState(checkpoint.dimension)
        validator.restore_checkpoint(checkpoint)
        return checkpoint
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid CCE checkpoint payload") from exc


__all__ = ["checkpoint_to_json", "checkpoint_from_json", "FORMAT", "FORMAT_VERSION"]
