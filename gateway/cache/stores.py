"""Key-value and vector storage behind the two caches.

Both a memory and a Redis implementation exist for the same reason the rate
limiter has both: memory is enough for one replica and keeps tests free of
infrastructure; Redis is what makes the cache shared, which is where the real
hit-rate gains come from once you run more than one gateway pod.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(slots=True)
class VectorEntry:
    key: str
    vector: np.ndarray
    payload: bytes
    created_at: float


class KVStore(Protocol):
    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: bytes, ttl_s: int) -> None: ...
    async def close(self) -> None: ...


class MemoryKVStore:
    def __init__(self, max_entries: int = 50_000) -> None:
        self._data: dict[str, tuple[bytes, float]] = {}
        self._max = max_entries
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> bytes | None:
        async with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            value, expires_at = hit
            if expires_at < time.monotonic():
                self._data.pop(key, None)
                return None
            return value

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        async with self._lock:
            if len(self._data) >= self._max:
                # Cheap eviction: drop the oldest-inserted 10%. A real LRU is
                # not worth the bookkeeping when Redis does it properly.
                for k in list(self._data.keys())[: max(1, self._max // 10)]:
                    self._data.pop(k, None)
            self._data[key] = (value, time.monotonic() + ttl_s)

    async def close(self) -> None:
        self._data.clear()


class RedisKVStore:
    def __init__(self, redis_client) -> None:
        self._redis = redis_client

    async def get(self, key: str) -> bytes | None:
        return await self._redis.get(key)

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        await self._redis.set(key, value, ex=ttl_s)

    async def close(self) -> None:
        await self._redis.aclose()


class VectorStore(Protocol):
    async def search(self, namespace: str, query: np.ndarray, limit: int) -> tuple[VectorEntry | None, float]: ...
    async def add(self, namespace: str, entry: VectorEntry, ttl_s: int, max_entries: int) -> None: ...
    async def size(self, namespace: str) -> int: ...
    async def close(self) -> None: ...


class MemoryVectorStore:
    """Brute-force cosine search over a bounded, per-namespace candidate set.

    Exact search over <=512 normalised 384-d vectors is a single 512x384
    matvec: ~0.2 ms with numpy, which is negligible beside a 100 ms+ upstream
    call. An ANN index (HNSW / Redis vector sets) only starts paying off in the
    10^5+ vectors range -- noted as the scaling step in DESIGN.md rather than
    built speculatively here.
    """

    def __init__(self) -> None:
        self._ns: dict[str, list[VectorEntry]] = {}
        self._lock = asyncio.Lock()

    async def search(self, namespace: str, query: np.ndarray, limit: int) -> tuple[VectorEntry | None, float]:
        async with self._lock:
            entries = self._ns.get(namespace)
            if not entries:
                return None, 0.0
            candidates = entries[-limit:]
            matrix = np.vstack([e.vector for e in candidates])
            sims = matrix @ query  # both sides are L2-normalised => cosine
            best = int(np.argmax(sims))
            return candidates[best], float(sims[best])

    async def add(self, namespace: str, entry: VectorEntry, ttl_s: int, max_entries: int) -> None:
        async with self._lock:
            bucket = self._ns.setdefault(namespace, [])
            cutoff = time.monotonic() - ttl_s
            bucket[:] = [e for e in bucket if e.created_at >= cutoff][-(max_entries - 1) :]
            bucket.append(entry)

    async def size(self, namespace: str) -> int:
        async with self._lock:
            return len(self._ns.get(namespace, []))

    async def close(self) -> None:
        self._ns.clear()


class RedisVectorStore:
    """Vectors in a Redis hash per namespace, fetched as one pipeline and
    scored in-process.

    Keeping the scoring client-side means this works on stock Redis with no
    modules; the hook for RediSearch/vector-sets is a drop-in replacement of
    `search` once the corpus outgrows brute force.
    """

    def __init__(self, redis_client, dim: int) -> None:
        self._redis = redis_client
        self._dim = dim

    def _vkey(self, namespace: str) -> str:
        return f"sc:v:{namespace}"

    def _pkey(self, namespace: str) -> str:
        return f"sc:p:{namespace}"

    async def search(self, namespace: str, query: np.ndarray, limit: int) -> tuple[VectorEntry | None, float]:
        raw = await self._redis.hgetall(self._vkey(namespace))
        if not raw:
            return None, 0.0
        keys = list(raw.keys())[-limit:]
        matrix = np.vstack(
            [np.frombuffer(raw[k], dtype=np.float32, count=self._dim) for k in keys]
        )
        sims = matrix @ query
        best = int(np.argmax(sims))
        best_key = keys[best]
        payload = await self._redis.hget(self._pkey(namespace), best_key)
        if payload is None:
            return None, 0.0
        key_str = best_key.decode() if isinstance(best_key, bytes) else str(best_key)
        return (
            VectorEntry(key=key_str, vector=matrix[best], payload=payload, created_at=time.time()),
            float(sims[best]),
        )

    async def add(self, namespace: str, entry: VectorEntry, ttl_s: int, max_entries: int) -> None:
        vkey, pkey = self._vkey(namespace), self._pkey(namespace)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.hset(vkey, entry.key, entry.vector.astype(np.float32).tobytes())
            pipe.hset(pkey, entry.key, entry.payload)
            pipe.expire(vkey, ttl_s)
            pipe.expire(pkey, ttl_s)
            await pipe.execute()
        # Trim oldest insertions when the namespace outgrows its budget.
        if await self._redis.hlen(vkey) > max_entries:
            fields = list(await self._redis.hkeys(vkey))
            drop = fields[: len(fields) - max_entries]
            if drop:
                await self._redis.hdel(vkey, *drop)
                await self._redis.hdel(pkey, *drop)

    async def size(self, namespace: str) -> int:
        return int(await self._redis.hlen(self._vkey(namespace)))

    async def close(self) -> None:
        await self._redis.aclose()
