"""Retry policy, retry budget, and admission control."""
from __future__ import annotations

import asyncio
import random

import pytest

from gateway.providers.base import UpstreamError
from gateway.queueing import AdmissionController, LoadShedError
from gateway.resilience.retry import RetryBudget, RetryPolicy, is_retryable


def test_backoff_grows_and_is_bounded():
    p = RetryPolicy(base_delay_ms=100, max_delay_ms=1000)
    rng = random.Random(0)
    ceilings = [max(p.delay_for(a, rng) for _ in range(200)) for a in (1, 2, 3, 10)]
    assert ceilings[0] <= 0.1 + 1e-9
    assert ceilings[1] > ceilings[0]
    assert all(c <= 1.0 + 1e-9 for c in ceilings), "max_delay must cap the ceiling"


def test_jitter_spreads_retries():
    """Identical delays recreate the spike that caused the failure."""
    p = RetryPolicy(base_delay_ms=100)
    rng = random.Random(1)
    delays = {round(p.delay_for(2, rng), 6) for _ in range(50)}
    assert len(delays) > 40, "full jitter should produce distinct delays"


def test_only_transient_failures_are_retryable():
    assert is_retryable(UpstreamError("overloaded", status_code=503))
    assert is_retryable(UpstreamError("rate limited", status_code=429))
    assert is_retryable(UpstreamError("socket closed", status_code=0))
    assert is_retryable(asyncio.TimeoutError())
    assert not is_retryable(UpstreamError("bad request", status_code=400))
    assert not is_retryable(UpstreamError("forbidden", status_code=403))
    assert not is_retryable(ValueError("programming error"))


async def test_retry_budget_caps_amplification():
    budget = RetryBudget(ratio=0.1, min_allowance=0)
    for _ in range(100):
        await budget.record_request()
    granted = 0
    for _ in range(50):
        if await budget.try_consume():
            granted += 1
    assert granted == 10, "10% of 100 requests"


async def test_retry_budget_allows_a_floor_for_low_traffic():
    """At 3 req/min, a 10% ratio would forbid every retry; the floor prevents
    that pathology."""
    budget = RetryBudget(ratio=0.1, min_allowance=3)
    await budget.record_request()
    granted = 0
    for _ in range(10):
        if await budget.try_consume():
            granted += 1
    assert granted == 3


async def test_admission_limits_concurrency():
    adm = AdmissionController(max_concurrent=2, queue_max_depth=100, queue_timeout_s=1.0)
    peak = 0

    async def worker():
        nonlocal peak
        async with adm.admit():
            peak = max(peak, adm.stats().in_flight)
            await asyncio.sleep(0.02)

    await asyncio.gather(*[worker() for _ in range(10)])
    assert peak <= 2


async def test_admission_sheds_beyond_queue_depth():
    adm = AdmissionController(max_concurrent=1, queue_max_depth=2, queue_timeout_s=5.0)
    shed = 0

    async def worker():
        nonlocal shed
        try:
            async with adm.admit():
                await asyncio.sleep(0.05)
        except LoadShedError:
            shed += 1

    await asyncio.gather(*[worker() for _ in range(12)])
    assert shed > 0, "saturation must shed rather than queue without bound"
    assert adm.stats().shed_total == shed


async def test_shedding_is_fast_not_slow():
    """The whole point: a shed request fails in ~0 ms, not after a timeout."""
    adm = AdmissionController(max_concurrent=1, queue_max_depth=0, queue_timeout_s=30.0)

    async with adm.admit():
        loop = asyncio.get_running_loop()
        start = loop.time()
        with pytest.raises(LoadShedError):
            async with adm.admit():
                pass
        assert loop.time() - start < 0.05


async def test_slots_are_released_on_exception():
    adm = AdmissionController(max_concurrent=1, queue_max_depth=4, queue_timeout_s=0.5)
    with pytest.raises(RuntimeError):
        async with adm.admit():
            raise RuntimeError("upstream blew up")
    async with adm.admit():
        assert adm.stats().in_flight == 1
