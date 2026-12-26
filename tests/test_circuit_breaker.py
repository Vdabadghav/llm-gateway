"""Breaker state machine, including the half-open probe path."""
from __future__ import annotations

import asyncio

from gateway.resilience.circuit_breaker import BreakerState, CircuitBreaker


async def test_trips_after_threshold_failures_in_window():
    b = CircuitBreaker("up", failure_threshold=3, window_s=10, open_s=0.1)
    for _ in range(2):
        assert await b.allow()
        await b.record(False)
    assert b.state is BreakerState.CLOSED, "must not trip below threshold"

    assert await b.allow()
    await b.record(False)
    assert b.state is BreakerState.OPEN
    assert not await b.allow(), "open breaker must reject immediately"


async def test_interleaved_successes_still_trip_on_degradation():
    """A provider at a high error rate never gives N consecutive failures, which
    is exactly why the window counts failures rather than a streak."""
    b = CircuitBreaker("up", failure_threshold=3, window_s=10, open_s=1)
    for ok in (False, True, False, True, False):
        await b.allow()
        await b.record(ok)
    assert b.state is BreakerState.OPEN


async def test_old_failures_leave_the_window():
    b = CircuitBreaker("up", failure_threshold=3, window_s=0.1, open_s=1)
    for _ in range(2):
        await b.allow()
        await b.record(False)
    await asyncio.sleep(0.15)  # window elapses
    await b.allow()
    await b.record(False)
    assert b.state is BreakerState.CLOSED, "stale failures must not accumulate"


async def test_half_open_probe_closes_on_success():
    b = CircuitBreaker("up", failure_threshold=1, window_s=10, open_s=0.05, half_open_max=1)
    await b.allow()
    await b.record(False)
    assert b.state is BreakerState.OPEN

    await asyncio.sleep(0.07)
    assert await b.allow(), "a probe should be admitted after the open period"
    assert b.state is BreakerState.HALF_OPEN
    await b.record(True)
    assert b.state is BreakerState.CLOSED


async def test_half_open_reopens_on_failed_probe():
    b = CircuitBreaker("up", failure_threshold=1, window_s=10, open_s=0.05, half_open_max=1)
    await b.allow()
    await b.record(False)
    await asyncio.sleep(0.07)
    await b.allow()
    await b.record(False)
    assert b.state is BreakerState.OPEN


async def test_half_open_limits_concurrent_probes():
    """Half-open must trickle, not flood a recovering upstream."""
    b = CircuitBreaker("up", failure_threshold=1, window_s=10, open_s=0.05, half_open_max=2)
    await b.allow()
    await b.record(False)
    await asyncio.sleep(0.07)

    admitted = [await b.allow() for _ in range(5)]
    assert sum(admitted) == 2


async def test_snapshot_reports_retry_after():
    b = CircuitBreaker("up", failure_threshold=1, window_s=10, open_s=5)
    await b.allow()
    await b.record(False)
    snap = b.snapshot()
    assert snap.state == "open" and 0 < snap.retry_after_s <= 5
