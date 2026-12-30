"""Atomic local snapshots for trusted, secret-free goal and monitor data."""
from __future__ import annotations

import json
import math
import os
import tempfile
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints

from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import InformationNeedProposal
from nsa.core.files import replace_file
from nsa.runtime import persistent_progress as progress
from nsa.runtime import persistent_strategy as strategy
from nsa.runtime.allocation import DecisionRecord, Depth, StrategyPerformance
from nsa.runtime.anticipation import AnticipationAssessment, AnticipationState
from nsa.runtime.persistent_cognition import (
    PersistentCognitionRunner,
    PersistentGoal,
    PersistentGoalCheckpoint,
)
from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.cognition.trends import Trend
from nsa.runtime.past_events import PastEvent
from nsa.runtime.state_contracts import (
    MemoryKind,
    MemoryRecord,
    MemoryValidation,
    PredictionOutcome,
    PredictionRecord,
    WorkspaceSnapshot,
)
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeState,
    PredictionCalibration,
    RuntimeSelfModel,
)

_RECORDS = (
    PersistentGoal, PersistentGoalCheckpoint, CognitiveRuntimeState, RuntimeSelfModel,
    LatentState, LatentSlot, Trend, PastEvent, PredictionCalibration, Prediction, PredictionOutcome, PredictionRecord, WorkspaceSnapshot,
    MemoryRecord, DecisionRecord, StrategyPerformance, AnticipationState, AnticipationAssessment,
    InformationNeedProposal, progress.ProgressSignal, progress.ProgressAssessment,
    progress.ProgressMonitorSnapshot, strategy.StrategyExperience, strategy.StrategyScore,
    strategy.StrategyRecommendation, strategy.StrategySelectorSnapshot,
)
_ENUMS = (Depth, MemoryKind, MemoryValidation)
_TYPES = {cls.__name__: cls for cls in (*_RECORDS, *_ENUMS)}
_FIELDS = {cls: get_type_hints(cls) for cls in _RECORDS}
_KEYS = {"version", "goal_id", "checkpoint", "state", "governance"}


def _matches(value: Any, hint: Any) -> bool:
    origin, args = get_origin(hint), get_args(hint)
    if hint is Any or type(value) is hint:
        return True
    if origin is UnionType:
        return any(_matches(value, option) for option in args)
    if origin is tuple and type(value) is tuple:
        if args[-1] is Ellipsis:
            return all(_matches(item, args[0]) for item in value)
        return len(value) == len(args) and all(
            _matches(item, expected) for item, expected in zip(value, args)
        )
    if origin is Mapping:
        return type(value) is dict and args == (str, Any)
    return hint is float and type(value) is int and math.isfinite(value)


def _encode(value: Any) -> Any:
    cls = type(value)
    if value is None or cls in (str, bool, int, float):
        return value
    if cls is list:
        return [_encode(item) for item in value]
    if cls is tuple:
        data = [_encode(item) for item in value]
    elif cls is dict:
        if any(type(key) is not str for key in value):
            raise ValueError("snapshot keys must be strings")
        data = {key: _encode(item) for key, item in value.items()}
    elif cls in _ENUMS:
        data = value.value
    elif cls in _FIELDS:
        data = {name: _encode(getattr(value, name)) for name in _FIELDS[cls]}
    else:
        raise ValueError(f"unsupported snapshot type: {cls.__name__}")
    return {"type": cls.__name__, "data": data}


def _decode(value: Any) -> Any:
    if type(value) is list:
        return [_decode(item) for item in value]
    if type(value) is not dict:
        if type(value) is float and not math.isfinite(value):
            raise ValueError("non-finite snapshot number")
        return value
    if value.keys() != {"type", "data"} or type(value["type"]) is not str:
        raise ValueError("invalid snapshot tag")
    tag, data = value["type"], value["data"]
    if tag == "tuple" and type(data) is list:
        return tuple(_decode(item) for item in data)
    if tag == "dict" and type(data) is dict:
        return {key: _decode(item) for key, item in data.items()}
    cls = _TYPES.get(tag)
    if cls is CognitiveRuntimeState and type(data) is dict:
        data = {"pending_appraisals": {"type": "tuple", "data": []}, **data}
        data = {"past_events": {"type": "tuple", "data": []}, **data}
        data = {"pending_retrieval": {"type": "tuple", "data": []}, **data}
        data = {"latent": None, "trends": {"type": "tuple", "data": []}, **data}  # absent from older checkpoints
    if cls in _ENUMS and type(data) is str:
        return cls(data)
    if cls not in _FIELDS or type(data) is not dict or data.keys() != _FIELDS[cls].keys():
        raise ValueError(f"unknown snapshot type or invalid fields: {tag}")
    fields = {name: _decode(item) for name, item in data.items()}
    for name, hint in _FIELDS[cls].items():
        if not _matches(fields[name], hint):
            raise ValueError(f"invalid type for {tag}.{name}")
    if fields.get("schema_version", 1) != 1:
        raise ValueError(f"unsupported {tag} schema version")
    return cls(**fields)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate snapshot key")
    return result


def _unpack(document: Any) -> tuple[PersistentGoalCheckpoint, CognitiveRuntimeState, dict | None]:
    if type(document) is not dict or document.keys() != _KEYS:
        raise ValueError("invalid goal snapshot")
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("unsupported goal store version")
    checkpoint = _decode(document["checkpoint"])
    state = _decode(document["state"])
    governance = _decode(document["governance"])
    if type(checkpoint) is not PersistentGoalCheckpoint or type(state) is not CognitiveRuntimeState:
        raise ValueError("invalid checkpoint or state")
    if governance is not None and type(governance) is not dict:
        raise ValueError("governance must be a dictionary")
    PersistentCognitionRunner._validate_checkpoint(checkpoint)
    if checkpoint.last_revision != state.revision:
        raise ValueError("checkpoint and state revision mismatch")
    if document["goal_id"] != checkpoint.goal.goal_id or (
        checkpoint.total_cycles and state.active_task != checkpoint.goal.objective
    ):
        raise ValueError("goal mismatch")
    return checkpoint, state, governance


class GoalStore:
    """One local generation. Callers supply secret-free data and serialize writers."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        # The file this store last wrote: (its identity, goal id, revision, cycles).
        self._written: tuple[tuple[int, int, int], str, int, int] | None = None

    def _file_identity(self) -> tuple[int, int, int]:
        found = self.path.stat()
        return found.st_ino, found.st_mtime_ns, found.st_size

    def _saved_position(self) -> tuple[str, int, int] | None:
        """Goal id, revision and cycles on disk. Reads the file only if someone else changed it."""
        if not self.path.is_file():
            return None
        if self._written is not None and self._written[0] == self._file_identity():
            return self._written[1:]
        try:
            checkpoint, state, _ = self.load()
        except (FileNotFoundError, ValueError):
            return None
        return checkpoint.goal.goal_id, state.revision, checkpoint.total_cycles

    @property
    def lock_path(self) -> Path:
        """Persistent sidecar path used to coordinate writers across processes."""
        return self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def _writer_lock(self):
        """Acquire a non-blocking OS advisory lock; never unlink the lock inode."""
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        locked = False
        try:
            if os.name == "posix":
                import fcntl

                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError("another process is writing this checkpoint") from error
                locked = True
            elif os.name == "nt":
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise RuntimeError("another process is writing this checkpoint") from error
                locked = True
            else:
                raise RuntimeError("checkpoint writer locking is unsupported on this platform")
            yield
        finally:
            if locked:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                elif os.name == "nt":
                    import msvcrt
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            os.close(descriptor)

    def save(
        self, checkpoint: PersistentGoalCheckpoint, state: CognitiveRuntimeState,
        *, governance: dict | None = None,
    ) -> None:
        with self._writer_lock():
            self._save_locked(checkpoint, state, governance=governance)

    def _save_locked(
        self, checkpoint: PersistentGoalCheckpoint, state: CognitiveRuntimeState,
        *, governance: dict | None = None,
    ) -> None:
        if type(checkpoint) is not PersistentGoalCheckpoint or type(checkpoint.goal) is not PersistentGoal:
            raise ValueError("invalid goal checkpoint")
        # A serialized writer lock prevents concurrent replacement, while this
        # monotonicity check prevents a caller holding an older in-memory copy
        # from replacing a newer committed revision or controller cycle.
        previous = self._saved_position()
        if previous is not None and previous[0] == checkpoint.goal.goal_id and (
            state.revision < previous[1] or checkpoint.total_cycles < previous[2]
        ):
            raise ValueError("stale checkpoint generation")
        try:
            document = {
                "version": 1, "goal_id": checkpoint.goal.goal_id,
                "checkpoint": _encode(checkpoint), "state": _encode(state),
                "governance": _encode(governance),
            }
            _unpack(document)
            payload = json.dumps(document, allow_nan=False, separators=(",", ":"))
        except (RecursionError, OverflowError) as error:
            raise ValueError("cyclic or out-of-range snapshot") from error

        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            replace_file(temporary_path, self.path)
            self._written = (
                self._file_identity(), checkpoint.goal.goal_id, state.revision, checkpoint.total_cycles,
            )
            self._fsync_parent_directory()
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _fsync_parent_directory(self) -> None:
        """Persist the rename metadata where the platform supports directory fsync.

        A failure here means the new generation is already atomically visible but
        its survival across sudden power loss is uncertain; the exception is
        intentionally propagated so callers do not mistake it for durable success.
        """
        if os.name != "posix":
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(self.path.parent, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def load(self) -> tuple[PersistentGoalCheckpoint, CognitiveRuntimeState, dict | None]:
        try:
            with self.path.open(encoding="utf-8") as stream:
                return _unpack(json.load(stream, object_pairs_hook=_unique_object))
        except (RecursionError, OverflowError) as error:
            raise ValueError("excessive nesting or out-of-range snapshot") from error