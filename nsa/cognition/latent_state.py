"""Latent state: vectors a model wrote and can read back on a later step.

The runtime owns the state; the model only proposes the next one. Vectors have
meaning only to the encoder that wrote them, carry no authority, and cannot be
audited by reading them.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def _vector(values) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(isfinite(value) for value in vector):
        raise ValueError("latent vectors must be non-empty and finite")
    return vector


class _Immutable:
    """Holds only strings, floats and tuples, so copies can share it."""

    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True, slots=True)
class LatentSlot(_Immutable):
    """One remembered item: ``address`` finds it, ``contents`` go into the model."""

    source: str
    address: tuple[float, ...]
    contents: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if type(self.source) is not str or not self.source:
            raise ValueError("latent source must be a non-empty string")
        object.__setattr__(self, "address", _vector(self.address))
        contents = tuple(_vector(vector) for vector in self.contents)
        if not contents or len({len(vector) for vector in contents}) > 1:
            raise ValueError("latent contents must be vectors of one length")
        object.__setattr__(self, "contents", contents)

    @property
    def size(self) -> int:
        """Numbers held, for bounding."""
        return len(self.address) + sum(map(len, self.contents))


@dataclass(frozen=True, slots=True)
class LatentState(_Immutable):
    """Slots written by one encoder, oldest first."""

    encoder: str
    slots: tuple[LatentSlot, ...] = ()

    def __post_init__(self) -> None:
        if type(self.encoder) is not str or not self.encoder:
            raise ValueError("latent encoder must be a non-empty string")
        slots = tuple(self.slots)
        if any(type(slot) is not LatentSlot for slot in slots):
            raise TypeError("latent slots must be LatentSlot")
        if len({(len(slot.address), len(slot.contents[0])) for slot in slots}) > 1:
            raise ValueError("latent slots must share dimensions")
        if len({slot.source for slot in slots}) != len(slots):
            raise ValueError("latent sources must be unique")
        object.__setattr__(self, "slots", slots)

    @property
    def size(self) -> int:
        """Numbers held, for bounding."""
        return sum(slot.size for slot in self.slots)


__all__ = ["LatentSlot", "LatentState"]
