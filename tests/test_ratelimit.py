"""Token bucket arithmetic and the two-dimension quota enforcer."""
from __future__ import annotations

import asyncio

import pytest

from gateway.ratelimit import MemoryRateLimiter, QuotaEnforcer, TenantLimits


async def test_burst_is_capped_then_refills():
    rl = MemoryRateLimiter()
    # 10/sec with a burst of 5: five immediate, sixth rejected.
    for i in range(5):
        d = await rl.acquire("k", rate_per_sec=10, burst=5)
        assert d.allowed, f"request {i} should be admitted within burst"

    denied = await rl.acquire("k", rate_per_sec=10, burst=5)
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(0.1, abs=0.05)

    await asyncio.sleep(0.25)  # ~2.5 tokens refilled
    assert (await rl.acquire("k", rate_per_sec=10, burst=5)).allowed


async def test_refill_never_exceeds_burst():
    rl = MemoryRateLimiter()
    await rl.acquire("k", rate_per_sec=1000, burst=3)
    await asyncio.sleep(0.05)  # would refill 50 tokens if uncapped
    allowed = 0
    for _ in range(10):
        if (await rl.acquire("k", rate_per_sec=1000, burst=3)).allowed:
            allowed += 1
    assert allowed <= 3, "bucket must not accumulate beyond burst"


async def test_keys_are_isolated():
    rl = MemoryRateLimiter()
    for _ in range(3):
        await rl.acquire("tenant-a", rate_per_sec=1, burst=3)
    assert not (await rl.acquire("tenant-a", rate_per_sec=1, burst=3)).allowed
    assert (await rl.acquire("tenant-b", rate_per_sec=1, burst=3)).allowed


async def test_tpm_dimension_reported_separately():
    quotas = QuotaEnforcer(MemoryRateLimiter())
    limits = TenantLimits(rpm=1000, tpm=100)  # tight on tokens, loose on requests

    first = await quotas.check("key1", limits, estimated_tokens=100)
    assert first.allowed

    second = await quotas.check("key1", limits, estimated_tokens=100)
    assert not second.allowed
    assert second.dimension == "tpm", "the token dimension must be the one reported"


async def test_rpm_checked_before_tpm():
    quotas = QuotaEnforcer(MemoryRateLimiter())
    limits = TenantLimits(rpm=1, tpm=10_000_000)
    assert (await quotas.check("key2", limits, 10)).allowed
    blocked = await quotas.check("key2", limits, 10)
    assert not blocked.allowed and blocked.dimension == "rpm"


async def test_settle_charges_underestimate():
    """A caller that under-declares tokens gets charged the difference."""
    limiter = MemoryRateLimiter()
    quotas = QuotaEnforcer(limiter)
    limits = TenantLimits(rpm=10_000, tpm=1_000)

    await quotas.check("key3", limits, estimated_tokens=100)
    await quotas.settle("key3", limits, delta_tokens=1_000)

    decision = await quotas.check("key3", limits, estimated_tokens=400)
    assert not decision.allowed, "settled overage must count against the bucket"


async def test_concurrent_acquire_does_not_overadmit():
    """The lock has to hold under concurrency, or limits are advisory."""
    rl = MemoryRateLimiter()
    results = await asyncio.gather(
        *[rl.acquire("hot", rate_per_sec=0.001, burst=20) for _ in range(200)]
    )
    assert sum(r.allowed for r in results) == 20
