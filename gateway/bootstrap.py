"""Composition root: builds every component from settings and wires them.

Having one factory means tests construct the *real* object graph with mock
upstreams and in-memory backends, rather than a parallel fake that drifts from
production behaviour.
"""
from __future__ import annotations

import logging
import os

from gateway.auth import Authenticator, Principal, hash_api_key
from gateway.cache.embedder import build_embedder
from gateway.cache.layer import ResponseCache
from gateway.cache.stores import (
    MemoryKVStore,
    MemoryVectorStore,
    RedisKVStore,
    RedisVectorStore,
)
from gateway.config import Settings, get_settings
from gateway.db import Database
from gateway.metering import Meter
from gateway.pipeline import Gateway
from gateway.providers.base import Provider
from gateway.providers.http_providers import AnthropicProvider, OpenAICompatibleProvider
from gateway.providers.mock import MockProvider
from gateway.queueing import AdmissionController
from gateway.ratelimit import (
    MemoryRateLimiter,
    QuotaEnforcer,
    RedisRateLimiter,
    TenantLimits,
)
from gateway.resilience.circuit_breaker import BreakerRegistry
from gateway.routing.registry import ModelRegistry, default_registry

log = logging.getLogger(__name__)

# Demo credentials, used when MySQL is disabled. Real deployments load keys
# from the api_keys table; see sql/002_seed.sql.
DEMO_KEYS: dict[str, Principal] = {
    "demo-key-acme": Principal(
        api_key_id="key_acme",
        tenant_id="acme",
        tenant_name="Acme Corp",
        limits=TenantLimits(rpm=100_000, tpm=50_000_000),
    ),
    "demo-key-globex": Principal(
        api_key_id="key_globex",
        tenant_id="globex",
        tenant_name="Globex",
        limits=TenantLimits(rpm=600, tpm=120_000),
    ),
    "demo-key-tiny": Principal(
        api_key_id="key_tiny",
        tenant_id="tiny",
        tenant_name="Tiny Startup",
        limits=TenantLimits(rpm=10, tpm=2_000),
    ),
}


def build_providers(settings: Settings) -> dict[str, Provider]:
    """Mock upstreams always exist so the service is runnable with no secrets.

    Real providers are added when their credentials are present, which keeps
    one code path for demo, CI and production.
    """
    providers: dict[str, Provider] = {
        "mock-primary": MockProvider("mock-primary", latency_p50_ms=120, latency_p99_ms=700, seed=1),
        "mock-secondary": MockProvider(
            "mock-secondary", latency_p50_ms=180, latency_p99_ms=900, seed=2
        ),
        "mock-small": MockProvider("mock-small", latency_p50_ms=60, latency_p99_ms=300, seed=3),
    }

    if os.getenv("OPENAI_API_KEY"):
        providers["openai"] = OpenAICompatibleProvider(
            "openai", "https://api.openai.com/v1", os.environ["OPENAI_API_KEY"]
        )
    if os.getenv("ANTHROPIC_API_KEY"):
        providers["anthropic"] = AnthropicProvider("anthropic", os.environ["ANTHROPIC_API_KEY"])
    return providers


def build_cache(settings: Settings) -> ResponseCache:
    embedder = build_embedder(settings.embedder, settings.embedding_dim)

    if settings.cache_backend == "redis":
        import redis.asyncio as aioredis

        client = aioredis.from_url(settings.redis_url)
        kv = RedisKVStore(client)
        vectors = RedisVectorStore(client, embedder.dim)
    else:
        kv = MemoryKVStore()
        vectors = MemoryVectorStore()

    return ResponseCache(
        kv=kv,
        vectors=vectors,
        embedder=embedder,
        exact_ttl_s=settings.exact_cache_ttl_s,
        semantic_enabled=settings.semantic_cache_enabled,
        semantic_ttl_s=settings.semantic_cache_ttl_s,
        semantic_threshold=settings.semantic_threshold,
        semantic_max_candidates=settings.semantic_max_candidates,
        semantic_max_temperature=settings.semantic_max_temperature,
    )


def build_quotas(settings: Settings) -> QuotaEnforcer:
    if settings.ratelimit_backend == "redis":
        import redis.asyncio as aioredis

        return QuotaEnforcer(RedisRateLimiter(aioredis.from_url(settings.redis_url)))
    return QuotaEnforcer(MemoryRateLimiter())


class Application:
    """Holds the object graph and owns startup/shutdown ordering."""

    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None):
        self.settings = settings or get_settings()
        self.db = Database(self.settings)
        self.registry = registry or default_registry()
        self.providers = build_providers(self.settings)
        self.cache = build_cache(self.settings)
        self.meter = Meter(self.db, self.settings)
        self.authenticator = Authenticator(self.db)

        for raw, principal in DEMO_KEYS.items():
            self.authenticator.add_static_key(raw, principal)

        self.gateway = Gateway(
            settings=self.settings,
            registry=self.registry,
            providers=self.providers,
            cache=self.cache,
            quotas=build_quotas(self.settings),
            admission=AdmissionController(
                max_concurrent=self.settings.max_concurrent_upstream,
                queue_max_depth=self.settings.queue_max_depth,
                queue_timeout_s=self.settings.queue_timeout_s,
            ),
            breakers=BreakerRegistry(
                failure_threshold=self.settings.breaker_failure_threshold,
                window_s=self.settings.breaker_window_s,
                open_s=self.settings.breaker_open_s,
                half_open_max=self.settings.breaker_half_open_max,
            ),
            meter=self.meter,
        )

    async def startup(self) -> None:
        await self.db.connect()
        await self.meter.start()
        log.info(
            "gateway ready: cache=%s ratelimit=%s mysql=%s providers=%s",
            self.settings.cache_backend,
            self.settings.ratelimit_backend,
            self.settings.mysql_enabled,
            ",".join(sorted(self.providers)),
        )

    async def shutdown(self) -> None:
        await self.meter.stop()
        for p in self.providers.values():
            await p.aclose()
        await self.cache.close()
        await self.db.close()


__all__ = ["Application", "DEMO_KEYS", "build_providers", "build_cache", "hash_api_key"]
