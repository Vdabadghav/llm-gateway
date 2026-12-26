"""Usage metering: buffer in memory, flush to MySQL in batches.

Writing one row per request synchronously would put a database round-trip on
every completion and make MySQL availability a hard dependency of serving
traffic. Instead, finished requests are appended to a bounded in-process queue
and a background task flushes them with executemany on an interval or when the
batch fills.

The queue is bounded on purpose: if MySQL is down, we drop metering rows (and
count the drops) rather than growing memory until the gateway is OOM-killed.
Losing billing granularity for a few minutes is recoverable; losing the
gateway is not. The hourly rollup is upserted in the same flush so the
dashboard and budget checks never scan the raw table.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from gateway.db import INSERT_REQUEST, UPSERT_ROLLUP, Database

log = logging.getLogger(__name__)


@dataclass(slots=True)
class UsageRecord:
    request_id: str
    tenant_id: str
    api_key_id: str
    model_requested: str
    deployment_id: str | None
    provider: str | None
    cache_tier: str
    similarity: float
    status_code: int
    error_code: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_micros: int
    saved_micros: int
    latency_ms: float
    upstream_latency_ms: float
    queue_wait_ms: float
    attempts: int
    created_at: float = field(default_factory=time.time)

    def as_row(self) -> tuple:
        return (
            self.request_id,
            self.tenant_id,
            self.api_key_id,
            self.model_requested,
            self.deployment_id,
            self.provider,
            self.cache_tier,
            round(self.similarity, 4),
            self.status_code,
            self.error_code,
            self.prompt_tokens,
            self.completion_tokens,
            self.cost_micros,
            self.saved_micros,
            round(self.latency_ms, 2),
            round(self.upstream_latency_ms, 2),
            round(self.queue_wait_ms, 2),
            self.attempts,
            datetime.fromtimestamp(self.created_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        )

    def hour_bucket(self) -> str:
        return datetime.fromtimestamp(self.created_at, tz=timezone.utc).strftime("%Y-%m-%d %H:00:00")


class Meter:
    def __init__(self, db: Database, settings, recent_size: int = 200) -> None:
        self._db = db
        self._s = settings
        self._queue: asyncio.Queue[UsageRecord] = asyncio.Queue(maxsize=settings.meter_queue_max)
        self._task: asyncio.Task | None = None
        self._stopping = asyncio.Event()

        # Always-on in-memory views so /admin/stats works with MySQL disabled.
        self.recent: deque[UsageRecord] = deque(maxlen=recent_size)
        self.totals: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "requests": 0,
                "cache_hits": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_micros": 0,
                "saved_micros": 0,
                "errors": 0,
            }
        )
        self.dropped = 0
        self.flushed = 0
        self.flush_failures = 0

    # ---- producer ------------------------------------------------------
    def record(self, rec: UsageRecord) -> None:
        self.recent.appendleft(rec)
        t = self.totals[rec.tenant_id]
        t["requests"] += 1
        t["cache_hits"] += 1 if rec.cache_tier != "none" else 0
        t["prompt_tokens"] += rec.prompt_tokens
        t["completion_tokens"] += rec.completion_tokens
        t["cost_micros"] += rec.cost_micros
        t["saved_micros"] += rec.saved_micros
        t["errors"] += 1 if rec.status_code >= 400 else 0

        if not self._db.enabled:
            return
        try:
            self._queue.put_nowait(rec)
        except asyncio.QueueFull:
            # Shed metering, never the request.
            self.dropped += 1

    # ---- consumer ------------------------------------------------------
    async def start(self) -> None:
        if self._db.enabled and self._task is None:
            self._task = asyncio.create_task(self._run(), name="meter-flusher")

    async def stop(self) -> None:
        self._stopping.set()
        if self._task is not None:
            await self._task
            self._task = None
        await self._flush_batch(self._drain())

    def _drain(self) -> list[UsageRecord]:
        batch: list[UsageRecord] = []
        while not self._queue.empty():
            batch.append(self._queue.get_nowait())
        return batch

    async def _run(self) -> None:
        interval = self._s.meter_flush_interval_s
        while not self._stopping.is_set():
            batch: list[UsageRecord] = []
            deadline = time.monotonic() + interval
            while len(batch) < self._s.meter_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
                except asyncio.TimeoutError:
                    break
            if batch:
                await self._flush_batch(batch)

    async def _flush_batch(self, batch: list[UsageRecord]) -> None:
        if not batch:
            return
        try:
            await self._db.execute_many(INSERT_REQUEST, [r.as_row() for r in batch])
            await self._db.execute_many(UPSERT_ROLLUP, _rollup_rows(batch))
            self.flushed += len(batch)
        except Exception:  # noqa: BLE001 - metering must never break serving
            self.flush_failures += 1
            log.exception("meter flush failed; dropping %d rows", len(batch))

    # ---- reporting -------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "queued": self._queue.qsize(),
            "flushed": self.flushed,
            "dropped": self.dropped,
            "flush_failures": self.flush_failures,
            "tenants": {k: dict(v) for k, v in self.totals.items()},
        }

    def recent_rows(self, limit: int = 50) -> list[dict]:
        out = []
        for r in list(self.recent)[:limit]:
            d = asdict(r)
            d["latency_ms"] = round(r.latency_ms, 2)
            d["upstream_latency_ms"] = round(r.upstream_latency_ms, 2)
            out.append(d)
        return out


def _rollup_rows(batch: list[UsageRecord]) -> list[tuple]:
    agg: dict[tuple[str, str], list[int]] = {}
    for r in batch:
        key = (r.tenant_id, r.hour_bucket())
        slot = agg.setdefault(key, [0, 0, 0, 0, 0, 0])
        slot[0] += 1
        slot[1] += 1 if r.cache_tier != "none" else 0
        slot[2] += r.prompt_tokens
        slot[3] += r.completion_tokens
        slot[4] += r.cost_micros
        slot[5] += r.saved_micros
    return [(t, h, *vals) for (t, h), vals in agg.items()]
