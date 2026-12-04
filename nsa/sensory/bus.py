"""Asynchronous sparse neural event bus with per-subscriber backpressure."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterator

from nsa.sensory.signals import NeuralSignal


class BackpressurePolicy(str, Enum):
    DROP_OLDEST = "drop_oldest"
    REJECT_NEW = "reject_new"


class BusClosedError(RuntimeError):
    pass


@dataclass(slots=True)
class _Subscription:
    queue: asyncio.Queue[NeuralSignal | None]
    policy: BackpressurePolicy
    dropped: int = 0
    closed: bool = False


class NeuralSubscription:
    """A subscriber-owned stream. Slow consumers do not block other regions."""

    def __init__(self, bus: "NeuralEventBus", key: int, state: _Subscription):
        self._bus, self._key, self._state = bus, key, state
        self._closed = False

    @property
    def dropped_count(self) -> int:
        return self._state.dropped

    async def get(self) -> NeuralSignal:
        if self._closed or self._state.closed:
            raise BusClosedError("subscription is closed")
        signal = await self._state.queue.get()
        if signal is None:
            raise BusClosedError("subscription is closed")
        return signal

    async def __aiter__(self) -> AsyncIterator[NeuralSignal]:
        while not self._closed:
            yield await self.get()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._bus.unsubscribe(self._key)


class NeuralEventBus:
    """Fan-out event bus; publication is non-blocking with explicit overflow policy.

    Each region receives its own bounded queue. The bus never silently converts
    signals to text, and one slow region cannot stall unrelated subscribers.
    """

    def __init__(self, *, default_capacity: int = 256):
        if default_capacity < 1:
            raise ValueError("default_capacity must be >= 1")
        self.default_capacity = int(default_capacity)
        self._subscriptions: dict[int, _Subscription] = {}
        self._next_key = 0
        self._closed = False
        self.published = 0
        self.rejected = 0

    def subscribe(
        self,
        *,
        capacity: int | None = None,
        policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST,
    ) -> NeuralSubscription:
        if self._closed:
            raise BusClosedError("event bus is closed")
        size = self.default_capacity if capacity is None else int(capacity)
        if size < 1:
            raise ValueError("capacity must be >= 1")
        key = self._next_key
        self._next_key += 1
        state = _Subscription(asyncio.Queue(maxsize=size), policy)
        self._subscriptions[key] = state
        return NeuralSubscription(self, key, state)

    def unsubscribe(self, key: int) -> None:
        state = self._subscriptions.pop(key, None)
        if state is not None:
            self._close_subscription(state)

    @staticmethod
    def _close_subscription(state: _Subscription) -> None:
        if state.closed:
            return
        state.closed = True
        # Discard pending data and wake a consumer blocked in get().
        while not state.queue.empty():
            try:
                state.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        state.queue.put_nowait(None)

    def publish(self, signal: NeuralSignal) -> int:
        """Fan out one signal; return the number of subscribers that accepted it."""
        if self._closed:
            raise BusClosedError("event bus is closed")
        accepted = 0
        for state in tuple(self._subscriptions.values()):
            if state.queue.full():
                if state.policy is BackpressurePolicy.REJECT_NEW:
                    state.dropped += 1
                    self.rejected += 1
                    continue
                try:
                    state.queue.get_nowait()
                    state.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            state.queue.put_nowait(signal)
            accepted += 1
        self.published += 1
        return accepted

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for state in tuple(self._subscriptions.values()):
            self._close_subscription(state)
        self._subscriptions.clear()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscriptions)
