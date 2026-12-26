"""Typed configuration, loaded from environment / .env with safe defaults.

Every setting has a default that lets the gateway boot with no external
dependencies at all (mock provider, in-process cache and rate limiter). That
property is what makes the test suite hermetic and the load benchmark free.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="GATEWAY_", extra="ignore", case_sensitive=False
    )

    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    service_name: str = "llm-gateway"

    # ---------- storage ----------
    mysql_enabled: bool = False
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "gateway"
    mysql_password: str = "gateway"
    mysql_db: str = "llm_gateway"
    mysql_pool_min: int = 2
    mysql_pool_max: int = 16

    cache_backend: Literal["memory", "redis"] = "memory"
    ratelimit_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"

    # ---------- admission control ----------
    # Bounded concurrency against upstreams. Past this, requests wait in a
    # bounded queue; past the queue depth they are shed with 503 immediately
    # rather than piling up latency for everyone (see DESIGN.md "Backpressure").
    max_concurrent_upstream: int = 64
    queue_max_depth: int = 256
    queue_timeout_s: float = 2.0

    # ---------- caching ----------
    exact_cache_ttl_s: int = 3600
    semantic_cache_enabled: bool = True
    semantic_threshold: float = 0.93
    semantic_cache_ttl_s: int = 1800
    semantic_max_candidates: int = 512
    # Above this temperature the caller is asking for variety, so serving a
    # neighbour's answer is wrong even if it is semantically close.
    semantic_max_temperature: float = 0.3
    embedder: Literal["hash", "sentence-transformers"] = "hash"
    embedding_dim: int = 384

    # ---------- resilience ----------
    breaker_failure_threshold: int = 5
    breaker_window_s: float = 30.0
    breaker_open_s: float = 15.0
    breaker_half_open_max: int = 2
    retry_max_attempts: int = 3
    retry_base_delay_ms: int = 50
    retry_max_delay_ms: int = 2000
    # Retries are capped as a fraction of total traffic so a broad upstream
    # outage cannot turn into a self-inflicted thundering herd.
    retry_budget_ratio: float = 0.1
    upstream_timeout_s: float = 30.0

    # ---------- metering ----------
    meter_flush_interval_s: float = 1.0
    meter_batch_size: int = 200
    meter_queue_max: int = 10_000

    # ---------- admin ----------
    admin_api_key: str = "dev-admin-key"
    stats_window_s: int = 300


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that patch the environment between cases."""
    get_settings.cache_clear()
