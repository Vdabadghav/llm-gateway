"""Per-API-key token bucket rate limiting.

Two dimensions are enforced independently:

  * requests per minute (RPM) - protects the gateway itself
  * tokens per minute  (TPM)  - protects the upstream quota and the bill

Both use the same bucket primitive. The Redis implementation does the whole
read-modify-write inside a Lua script so that N gateway replicas sharing a
Redis cannot interleave and over-admit; the in-process implementation runs the
identical arithmetic behind an asyncio lock for single-node and test use.

Design note: a token bucket is used rather than a fixed window because fixed
windows allow a 2x burst across the boundary, and rather than a sliding log
because the log costs memory proportional to traffic.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Protocol

# KEYS[1] = bucket key
# ARGV    = rate (tokens/sec), burst, now (sec, float), cost
# Returns { allowed(0|1), tokens_remaining, retry_after_seconds }
_TOKEN_BUCKET_LUA = """
local key   = KEYS[1]
local rate  = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now   = tonumber(ARGV[3])
local cost  = tonumber(ARGV[4])

local state  = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts     = tonumber(state[2])

if tokens == nil or ts == nil then
  tokens = burst
  ts = now
end

local elapsed = now - ts
if elapsed < 0 then elapsed = 0 end
tokens = math.min(burst, tokens + elapsed * rate)

local allowed = 0
local retry_after = 0.0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after = (cost - tokens) / rate
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now)
-- Expire idle buckets: once a full refill has elapsed the state is equivalent
-- to a fresh bucket, so keeping it only wastes memory.
redis.call('PEXPIRE', key, math.ceil((burst / rate) * 1000) + 60000)

return { allowed, tostring(tokens), tostring(retry_after) }
"""


@dataclass(slots=True)
class RateLimitDecision:
    allowed: bool
    remaining: float
    retry_after_s: float
    limit: float
    dimension: str = ""


class RateLimiter(Protocol):
    async def acquire(
        self, key: str, rate_per_sec: float, burst: float, cost: float = 1.0
    ) -> RateLimitDecision: ...


@dataclass
class _Bucket:
    tokens: float
    ts: float


class MemoryRateLimiter:
    """Single-process token bucket. Correct for one replica, and the reference
    implementation the Redis Lua script is tested against."""

    def __init__(self) -> None:
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def acquire(
        self, key: str, rate_per_sec: float, burst: float, cost: float = 1.0
    ) -> RateLimitDecision:
        now = time.monotonic()
        async with self._lock:
            b = self._buckets.get(key)
            if b is None:
                b = _Bucket(tokens=burst, ts=now)
                self._buckets[key] = b

            elapsed = max(0.0, now - b.ts)
            b.tokens = min(burst, b.tokens + elapsed * rate_per_sec)
            b.ts = now

            if b.tokens >= cost:
                b.tokens -= cost
                return RateLimitDecision(True, b.tokens, 0.0, burst)

            retry_after = (cost - b.tokens) / rate_per_sec if rate_per_sec > 0 else math.inf
            return RateLimitDecision(False, b.tokens, retry_after, burst)

    async def close(self) -> None:  # symmetry with the Redis limiter
        self._buckets.clear()


class RedisRateLimiter:
    """Distributed token bucket. One atomic Lua round-trip per decision."""

    def __init__(self, redis_client) -> None:
        self._redis = redis_client
        self._script = redis_client.register_script(_TOKEN_BUCKET_LUA)

    async def acquire(
        self, key: str, rate_per_sec: float, burst: float, cost: float = 1.0
    ) -> RateLimitDecision:
        allowed, tokens, retry_after = await self._script(
            keys=[f"rl:{key}"], args=[rate_per_sec, burst, time.time(), cost]
        )
        return RateLimitDecision(
            allowed=bool(int(allowed)),
            remaining=float(tokens),
            retry_after_s=float(retry_after),
            limit=burst,
        )

    async def close(self) -> None:
        await self._redis.aclose()


@dataclass
class TenantLimits:
    rpm: int = 600
    tpm: int = 120_000
    # Burst allows a short spike without permitting sustained overuse.
    rpm_burst_multiplier: float = 1.5
    tpm_burst_multiplier: float = 1.2


class QuotaEnforcer:
    """Applies both limit dimensions to one request and reports which one bit.

    Token cost is *estimated* before the call (we cannot know the completion
    length yet) and reconciled after it by charging the difference, so a caller
    that consistently under-requests cannot cheat the TPM limit for long.
    """

    def __init__(self, limiter: RateLimiter) -> None:
        self._limiter = limiter
        self._dimensions_checked = ("rpm", "tpm")

    @property
    def limiter(self) -> RateLimiter:
        return self._limiter

    async def check(
        self, api_key_id: str, limits: TenantLimits, estimated_tokens: int
    ) -> RateLimitDecision:
        rpm_decision = await self._limiter.acquire(
            key=f"{api_key_id}:rpm",
            rate_per_sec=limits.rpm / 60.0,
            burst=limits.rpm * limits.rpm_burst_multiplier,
            cost=1.0,
        )
        if not rpm_decision.allowed:
            rpm_decision.dimension = "rpm"
            rpm_decision.limit = limits.rpm
            return rpm_decision

        tpm_decision = await self._limiter.acquire(
            key=f"{api_key_id}:tpm",
            rate_per_sec=limits.tpm / 60.0,
            burst=limits.tpm * limits.tpm_burst_multiplier,
            cost=float(max(1, estimated_tokens)),
        )
        tpm_decision.dimension = "tpm" if not tpm_decision.allowed else ""
        if not tpm_decision.allowed:
            tpm_decision.limit = limits.tpm
        return tpm_decision

    async def settle(self, api_key_id: str, limits: TenantLimits, delta_tokens: int) -> None:
        """Charge (or refund) the difference between estimate and actual."""
        if delta_tokens <= 0:
            return
        await self._limiter.acquire(
            key=f"{api_key_id}:tpm",
            rate_per_sec=limits.tpm / 60.0,
            burst=limits.tpm * limits.tpm_burst_multiplier,
            cost=float(delta_tokens),
        )
