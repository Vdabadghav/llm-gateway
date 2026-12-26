"""Admission control: bounded concurrency with explicit load shedding.

Without this, an upstream slowdown turns into unbounded in-flight requests:
memory grows, every client sees p99 climb, and the gateway dies with the
upstream. Instead we keep a hard ceiling on concurrent upstream calls, let a
bounded number wait briefly, and shed the rest immediately with 503 +
Retry-After.

Shedding fast is kinder than queueing forever: a client that gets a 503 in 1ms
can fail over, while one that gets a 504 after 30s has wasted its own budget.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass


class LoadShedError(Exception):
    def __init__(self, queue_depth: int, retry_after_s: float) -> None:
        super().__init__("gateway saturated")
        self.queue_depth = queue_depth
        self.retry_after_s = retry_after_s


@dataclass
class AdmissionStats:
    in_flight: int
    waiting: int
    capacity: int
    queue_max_depth: int
    shed_total: int
    admitted_total: int
    wait_timeout_total: int


class AdmissionController:
    def __init__(
        self, max_concurrent: int = 64, queue_max_depth: int = 256, queue_timeout_s: float = 2.0
    ) -> None:
        self._sem = asyncio.Semaphore(max_concurrent)
        self._capacity = max_concurrent
        self._queue_max_depth = queue_max_depth
        self._queue_timeout_s = queue_timeout_s

        self._in_flight = 0
        self._waiting = 0
        self._shed_total = 0
        self._admitted_total = 0
        self._wait_timeout_total = 0

    def stats(self) -> AdmissionStats:
        return AdmissionStats(
            in_flight=self._in_flight,
            waiting=self._waiting,
            capacity=self._capacity,
            queue_max_depth=self._queue_max_depth,
            shed_total=self._shed_total,
            admitted_total=self._admitted_total,
            wait_timeout_total=self._wait_timeout_total,
        )

    @asynccontextmanager
    async def admit(self):
        # Only a request that would have to *wait* can be shed. With a slot
        # free we admit immediately, which keeps queue_max_depth=0 meaning
        # "never queue" rather than "never serve".
        if self._sem.locked() and self._waiting >= self._queue_max_depth:
            self._shed_total += 1
            raise LoadShedError(self._waiting, retry_after_s=self._queue_timeout_s)

        self._waiting += 1
        start = time.perf_counter()
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self._queue_timeout_s)
        except asyncio.TimeoutError:
            self._waiting -= 1
            self._shed_total += 1
            self._wait_timeout_total += 1
            raise LoadShedError(self._waiting, retry_after_s=self._queue_timeout_s) from None
        else:
            self._waiting -= 1

        self._in_flight += 1
        self._admitted_total += 1
        queue_wait_s = time.perf_counter() - start
        try:
            yield queue_wait_s
        finally:
            self._in_flight -= 1
            self._sem.release()
