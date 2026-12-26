"""API key authentication and tenant resolution.

Keys are never stored in plaintext: the database holds a SHA-256 hash, and
lookups hash the presented key. Successful lookups are cached in-process for a
few seconds, which keeps a hot path of thousands of req/s from turning into
thousands of MySQL round-trips while still letting a revoked key die quickly.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from gateway.db import SELECT_API_KEY, Database
from gateway.ratelimit import TenantLimits
from gateway.schemas import GatewayError


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(slots=True)
class Principal:
    api_key_id: str
    tenant_id: str
    tenant_name: str
    limits: TenantLimits
    monthly_budget_micros: int = 0


class Authenticator:
    def __init__(self, db: Database, cache_ttl_s: float = 5.0) -> None:
        self._db = db
        self._ttl = cache_ttl_s
        self._cache: dict[str, tuple[Principal, float]] = {}
        # Used when MySQL is disabled (tests, local demo, CI).
        self._static: dict[str, Principal] = {}

    def add_static_key(self, raw_key: str, principal: Principal) -> None:
        self._static[hash_api_key(raw_key)] = principal

    async def authenticate(self, raw_key: str | None) -> Principal:
        if not raw_key:
            raise GatewayError(401, "missing_api_key", "Provide an API key in X-API-Key.")

        key_hash = hash_api_key(raw_key)

        cached = self._cache.get(key_hash)
        if cached and cached[1] > time.monotonic():
            return cached[0]

        principal = self._static.get(key_hash)
        if principal is None and self._db.enabled:
            row = await self._db.fetch_one(SELECT_API_KEY, (key_hash,))
            if row is None:
                raise GatewayError(401, "invalid_api_key", "API key not recognised.")
            if not row["key_enabled"] or not row["tenant_enabled"]:
                raise GatewayError(403, "key_disabled", "This API key has been disabled.")
            principal = Principal(
                api_key_id=str(row["api_key_id"]),
                tenant_id=str(row["tenant_id"]),
                tenant_name=row["tenant_name"],
                limits=TenantLimits(rpm=int(row["rpm"]), tpm=int(row["tpm"])),
                monthly_budget_micros=int(row["monthly_budget_micros"] or 0),
            )

        if principal is None:
            raise GatewayError(401, "invalid_api_key", "API key not recognised.")

        self._cache[key_hash] = (principal, time.monotonic() + self._ttl)
        return principal

    def invalidate(self) -> None:
        self._cache.clear()
