"""Retry with exponential backoff, full jitter, and a global retry budget.

Full jitter (`sleep = random(0, base * 2**attempt)`) is used rather than plain
exponential backoff because synchronised clients retrying at identical delays
reproduce the very spike that caused the first failure.

The retry *budget* is the part most implementations miss: if an upstream is
failing broadly, per-request retries multiply load at the exact moment the
upstream can least absorb it. We cap retries at a fraction of recent traffic
(default 10%), so a total outage costs 1.1x load, not 3x.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass


class RetryBudgetExhausted(Exception):
    pass


@dataclass(slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_ms: int = 50
    max_delay_ms: int = 2000

    def delay_for(self, attempt: int, rng: random.Random | None = None) -> float:
        """attempt is 1-based: the delay *before* attempt N+1."""
        r = rng or random
        ceiling_ms = min(self.max_delay_ms, self.base_delay_ms * (2 ** (attempt - 1)))
        return r.uniform(0.0, ceiling_ms) / 1000.0


class RetryBudget:
    """Sliding-window ratio limiter for retries."""

    def __init__(self, ratio: float = 0.1, window_s: float = 10.0, min_allowance: int = 3) -> None:
        self._ratio = ratio
        self._window_s = window_s
        self._min_allowance = min_allowance
        self._requests: deque[float] = deque()
        self._retries: deque[float] = deque()
        self._lock = asyncio.Lock()

    def _evict(self, now: float) -> None:
        cutoff = now - self._window_s
        for dq in (self._requests, self._retries):
            while dq and dq[0] < cutoff:
                dq.popleft()

    async def record_request(self) -> None:
        async with self._lock:
            now = time.monotonic()
            self._requests.append(now)
            self._evict(now)

    async def try_consume(self) -> bool:
        async with self._lock:
            now = time.monotonic()
            self._evict(now)
            allowance = max(self._min_allowance, int(len(self._requests) * self._ratio))
            if len(self._retries) >= allowance:
                return False
            self._retries.append(now)
            return True

    def stats(self) -> dict[str, float]:
        now = time.monotonic()
        self._evict(now)
        return {
            "requests_in_window": len(self._requests),
            "retries_in_window": len(self._retries),
            "allowance": max(self._min_allowance, int(len(self._requests) * self._ratio)),
        }


RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def is_retryable(exc: BaseException) -> bool:
    """Only idempotent-safe, transient conditions are retried.

    A 400 or 401 will fail identically on the next attempt, so retrying it
    only burns budget and latency.
    """
    from gateway.providers.base import UpstreamError

    if isinstance(exc, asyncio.TimeoutError):
        return True
    if isinstance(exc, UpstreamError):
        return exc.status_code in RETRYABLE_STATUS or exc.status_code == 0
    return False
