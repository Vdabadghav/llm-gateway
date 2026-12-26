#!/usr/bin/env python3
"""Microbenchmark of the cache's own CPU cost.

Run after the load benchmark showed that enabling the semantic tier reduced
throughput on a 2-core host: the cache is not free, and the question is how
expensive each part of it is relative to the upstream call it avoids.

  python bench/microbench_cache.py
"""
from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from gateway.cache.embedder import HashingEmbedder  # noqa: E402
from gateway.cache.layer import ResponseCache, discriminators  # noqa: E402
from gateway.cache.stores import MemoryKVStore, MemoryVectorStore, VectorEntry  # noqa: E402
from gateway.schemas import ChatChoice, ChatRequest, ChatResponse, Message, Usage  # noqa: E402

PROMPT = (
    "The staging replica silently truncates long fields. "
    "Suggest three hypotheses ranked by likelihood."
)


def timeit(fn, iterations: int) -> dict[str, float]:
    samples = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    return {
        "mean_ms": statistics.fmean(samples),
        "p50_ms": samples[len(samples) // 2],
        "p99_ms": samples[min(len(samples) - 1, int(len(samples) * 0.99))],
    }


async def main() -> None:
    embedder = HashingEmbedder(dim=384)
    rows = []

    rows.append(("embed one prompt (hashing, 384-d)", timeit(lambda: embedder.encode(PROMPT), 2000)))
    rows.append(("extract discriminators (regex)", timeit(lambda: discriminators(PROMPT), 2000)))

    req = ChatRequest(model="chat-default", messages=[Message(role="user", content=PROMPT)])
    rows.append(("exact key (canonicalise + sha256)", timeit(lambda: ResponseCache.exact_key("acme", req), 2000)))

    for n in (64, 512, 4096):
        matrix = np.random.randn(n, 384).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        query = embedder.encode(PROMPT)
        rows.append((f"cosine search over {n:,} vectors", timeit(lambda m=matrix: int(np.argmax(m @ query)), 500)))

    # Full lookup path on a warm namespace.
    cache = ResponseCache(
        kv=MemoryKVStore(), vectors=MemoryVectorStore(), embedder=embedder,
        exact_ttl_s=60, semantic_enabled=True, semantic_ttl_s=60,
        semantic_threshold=0.93, semantic_max_candidates=512, semantic_max_temperature=0.3,
    )
    response = ChatResponse(
        id="x", created=0, model="m",
        choices=[ChatChoice(message=Message(role="assistant", content="answer " * 40))],
        usage=Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
    )
    for i in range(512):
        await cache.store("acme", ChatRequest(
            model="chat-default",
            messages=[Message(role="user", content=f"{PROMPT} variation {i} of many")],
        ), response)

    loop_samples = []
    miss_req = ChatRequest(
        model="chat-default", messages=[Message(role="user", content="a wholly unrelated question")]
    )
    for _ in range(500):
        t0 = time.perf_counter()
        await cache.lookup("acme", miss_req)
        loop_samples.append((time.perf_counter() - t0) * 1000)
    loop_samples.sort()
    rows.append((
        "full lookup, miss, 512-vector namespace",
        {
            "mean_ms": statistics.fmean(loop_samples),
            "p50_ms": loop_samples[len(loop_samples) // 2],
            "p99_ms": loop_samples[int(len(loop_samples) * 0.99)],
        },
    ))

    hit_req = ChatRequest(
        model="chat-default", messages=[Message(role="user", content=f"{PROMPT} variation 7 of many")]
    )
    hit_samples = []
    for _ in range(500):
        t0 = time.perf_counter()
        await cache.lookup("acme", hit_req)
        hit_samples.append((time.perf_counter() - t0) * 1000)
    hit_samples.sort()
    rows.append((
        "full lookup, exact hit",
        {
            "mean_ms": statistics.fmean(hit_samples),
            "p50_ms": hit_samples[len(hit_samples) // 2],
            "p99_ms": hit_samples[int(len(hit_samples) * 0.99)],
        },
    ))

    print(f"\n{'operation':44s} {'mean':>9} {'p50':>9} {'p99':>9}")
    print("-" * 74)
    for name, m in rows:
        print(f"{name:44s} {m['mean_ms']:8.3f}ms {m['p50_ms']:8.3f}ms {m['p99_ms']:8.3f}ms")
    print()


if __name__ == "__main__":
    asyncio.run(main())
