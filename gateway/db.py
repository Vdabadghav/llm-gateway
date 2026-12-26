"""MySQL access: a connection pool and the handful of statements we need.

Nothing on the hot request path touches MySQL synchronously. Auth is read
through a short-TTL in-process cache, and usage rows are written by a
background batch flusher (see metering.py). MySQL is the system of record for
billing and the source for the dashboard, not a dependency of request latency.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

log = logging.getLogger(__name__)


class Database:
    def __init__(self, settings) -> None:
        self._s = settings
        self._pool = None
        self.enabled = bool(settings.mysql_enabled)

    async def connect(self) -> None:
        if not self.enabled:
            log.info("MySQL disabled; running with in-memory metering only")
            return
        import aiomysql  # imported lazily so the dep is optional in tests

        self._pool = await aiomysql.create_pool(
            host=self._s.mysql_host,
            port=self._s.mysql_port,
            user=self._s.mysql_user,
            password=self._s.mysql_password,
            db=self._s.mysql_db,
            minsize=self._s.mysql_pool_min,
            maxsize=self._s.mysql_pool_max,
            autocommit=True,
            charset="utf8mb4",
        )
        log.info("MySQL pool ready (%s..%s conns)", self._s.mysql_pool_min, self._s.mysql_pool_max)

    async def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None

    async def fetch_one(self, sql: str, args: Sequence[Any] = ()) -> dict | None:
        if self._pool is None:
            return None
        import aiomysql

        async with self._pool.acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cur:
                await cur.execute(sql, args)
                return await cur.fetchone()

    async def fetch_all(self, sql: str, args: Sequence[Any] = ()) -> list[dict]:
        if self._pool is None:
            return []
        import aiomysql

        async with self._pool.acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cur:
                await cur.execute(sql, args)
                return list(await cur.fetchall())

    async def execute_many(self, sql: str, rows: Sequence[Sequence[Any]]) -> int:
        if self._pool is None or not rows:
            return 0
        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(sql, rows)
                return cur.rowcount


# ---------------------------------------------------------------- statements
INSERT_REQUEST = """
INSERT INTO requests
  (request_id, tenant_id, api_key_id, model_requested, deployment_id, provider,
   cache_tier, similarity, status_code, error_code, prompt_tokens, completion_tokens,
   cost_micros, saved_micros, latency_ms, upstream_latency_ms, queue_wait_ms,
   attempts, created_at)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
"""

UPSERT_ROLLUP = """
INSERT INTO usage_hourly
  (tenant_id, hour_bucket, requests, cache_hits, prompt_tokens, completion_tokens,
   cost_micros, saved_micros)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
ON DUPLICATE KEY UPDATE
  requests          = requests + VALUES(requests),
  cache_hits        = cache_hits + VALUES(cache_hits),
  prompt_tokens     = prompt_tokens + VALUES(prompt_tokens),
  completion_tokens = completion_tokens + VALUES(completion_tokens),
  cost_micros       = cost_micros + VALUES(cost_micros),
  saved_micros      = saved_micros + VALUES(saved_micros)
"""

SELECT_API_KEY = """
SELECT k.id AS api_key_id, k.tenant_id, k.rpm, k.tpm, k.monthly_budget_micros,
       k.enabled AS key_enabled, t.name AS tenant_name, t.enabled AS tenant_enabled
FROM api_keys k
JOIN tenants t ON t.id = k.tenant_id
WHERE k.key_hash = %s
"""

SELECT_MONTH_SPEND = """
SELECT COALESCE(SUM(cost_micros), 0) AS spent
FROM usage_hourly
WHERE tenant_id = %s AND hour_bucket >= %s
"""
