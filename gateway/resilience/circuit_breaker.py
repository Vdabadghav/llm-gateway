"""Per-upstream circuit breaker with a sliding failure window.

States
------
CLOSED     - traffic flows; failures are counted in a time window
OPEN       - traffic is rejected immediately for `open_s`, giving the upstream
             room to recover instead of being hammered while it is down
HALF_OPEN  - a small number of probes are let through; success closes the
             breaker, a single failure re-opens it

A sliding window is used rather than a consecutive-failure counter because a
provider degrading to a 40% error rate never produces five failures in a row
but is still unusable.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    def __init__(self, name: str, retry_after_s: float) -> None:
        super().__init__(f"circuit open for {name}")
        self.name = name
        self.retry_after_s = retry_after_s


@dataclass
class BreakerSnapshot:
    name: str
    state: str
    failures_in_window: int
    successes_in_window: int
    opened_at: float | None
    retry_after_s: float


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        window_s: float = 30.0,
        open_s: float = 15.0,
        half_open_max: int = 2,
        clock=time.monotonic,
    ) -> None:
        self.name = name
        self._failure_threshold = failure_threshold
        self._window_s = window_s
        self._open_s = open_s
        self._half_open_max = half_open_max
        self._clock = clock

        self._events: deque[tuple[float, bool]] = deque()  # (ts, ok)
        self._state = BreakerState.CLOSED
        self._opened_at: float | None = None
        self._half_open_inflight = 0
        self._lock = asyncio.Lock()

    # ---- introspection -------------------------------------------------
    @property
    def state(self) -> BreakerState:
        return self._state

    def snapshot(self) -> BreakerSnapshot:
        self._evict()
        failures = sum(1 for _, ok in self._events if not ok)
        successes = len(self._events) - failures
        retry_after = 0.0
        if self._state is BreakerState.OPEN and self._opened_at is not None:
            retry_after = max(0.0, self._open_s - (self._clock() - self._opened_at))
        return BreakerSnapshot(
            name=self.name,
            state=self._state.value,
            failures_in_window=failures,
            successes_in_window=successes,
            opened_at=self._opened_at,
            retry_after_s=round(retry_after, 3),
        )

    # ---- gate ----------------------------------------------------------
    async def allow(self) -> bool:
        async with self._lock:
            now = self._clock()
            if self._state is BreakerState.OPEN:
                assert self._opened_at is not None
                if now - self._opened_at >= self._open_s:
                    self._state = BreakerState.HALF_OPEN
                    self._half_open_inflight = 0
                else:
                    return False

            if self._state is BreakerState.HALF_OPEN:
                if self._half_open_inflight >= self._half_open_max:
                    return False
                self._half_open_inflight += 1
            return True

    async def record(self, ok: bool) -> None:
        async with self._lock:
            now = self._clock()
            self._events.append((now, ok))
            self._evict()

            if self._state is BreakerState.HALF_OPEN:
                self._half_open_inflight = max(0, self._half_open_inflight - 1)
                if ok:
                    # One good probe is enough: close and forget old failures so
                    # the stale window cannot immediately trip us again.
                    self._state = BreakerState.CLOSED
                    self._opened_at = None
                    self._events.clear()
                else:
                    self._trip(now)
                return

            if not ok and self._state is BreakerState.CLOSED:
                failures = sum(1 for _, o in self._events if not o)
                if failures >= self._failure_threshold:
                    self._trip(now)

    def _trip(self, now: float) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = now
        self._half_open_inflight = 0

    def _evict(self) -> None:
        cutoff = self._clock() - self._window_s
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()


class BreakerRegistry:
    """One breaker per deployment, created lazily."""

    def __init__(self, **defaults) -> None:
        self._defaults = defaults
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        b = self._breakers.get(name)
        if b is None:
            b = CircuitBreaker(name, **self._defaults)
            self._breakers[name] = b
        return b

    def snapshots(self) -> list[BreakerSnapshot]:
        return [b.snapshot() for b in self._breakers.values()]
