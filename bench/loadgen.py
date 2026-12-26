#!/usr/bin/env python3
"""Closed-loop load generator for the gateway.

Why not only Locust: Locust is in the repo for interactive runs, but a
single-file asyncio generator is what the README's numbers come from, because
it keeps the client cheap (one event loop, no per-user greenlet) so the
measurement reflects the gateway rather than the harness.

Traffic model
-------------
Real LLM traffic is not uniform. A small number of prompts are very popular
(FAQ-style questions, retried requests, polling) and the tail is unique. We
sample prompts from a Zipf distribution over a pool, and a configurable share
of requests are *paraphrases* of a pool prompt rather than exact repeats, so
the exact and semantic tiers are both exercised the way they would be in
production.

Usage
-----
  python bench/loadgen.py --url http://127.0.0.1:8080 --concurrency 64 \
      --duration 30 --pool 200 --zipf 1.2 --paraphrase-rate 0.25
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field

import httpx

TOPICS = [
    "reset a forgotten password", "export invoices to CSV", "change the billing email",
    "configure SSO with Okta", "rotate an API key", "set up webhook retries",
    "explain the rate limit headers", "upgrade from the starter plan",
    "delete a workspace member", "restore a deleted project",
    "connect a custom domain", "enable two-factor authentication",
    "debug a 502 from the API", "bulk import users from CSV",
    "set a monthly spend cap", "read the audit log",
]
TEMPLATES = [
    "How do I {t}?", "What is the process to {t}?", "Steps to {t}, please.",
    "Can you walk me through how to {t}?", "I need to {t} - where do I start?",
    "Guide for {t}", "{t} - documentation link?",
]
PARAPHRASE_TEMPLATES = [
    "how do i {t}", "How do I {t}", "How do I {t}?  ", "HOW DO I {t}?",
    "How do I {t} ?",
]

# Vocabulary for genuinely novel prompts. An earlier version generated these by
# appending a ticket number to one sentence, which made every "novel" prompt a
# near-duplicate of the last -- the semantic tier matched them to each other and
# reported an 88% hit rate that was almost entirely false hits. Novel traffic has
# to be lexically novel, so these are composed from independent fragments.
_SUBJECTS = [
    "the retry middleware", "our ingest worker", "the nightly export",
    "the staging replica", "this migration script", "the webhook consumer",
    "our Terraform module", "the payments reconciler", "this Kafka consumer group",
    "the search indexer", "our feature-flag service", "the image resizer",
]
_PROBLEMS = [
    "keeps dropping connections under load", "produces duplicate rows after a restart",
    "times out only in the EU region", "leaks file descriptors overnight",
    "serialises writes it should batch", "retries non-idempotent calls",
    "reports healthy while returning errors", "rebalances on every deploy",
    "holds a lock far longer than expected", "silently truncates long fields",
]
_ASKS = [
    "What should I check first?", "Write a short postmortem outline.",
    "Suggest three hypotheses ranked by likelihood.", "What metric would confirm this?",
    "How would you reproduce it locally?", "Draft a one-paragraph status update.",
    "What is the least risky mitigation?", "Which logs would you pull?",
]


def zipf_cdf(n: int, s: float) -> list[float]:
    """Normalised cumulative 1/r^s over n ranks.

    The first run of this harness drew ranks with `paretovariate`, which put
    ~80% of traffic on two prompts and produced a 99% hit rate -- a number that
    says more about the generator than the gateway. A real Zipf over the whole
    pool keeps the head heavy and the tail long, which is what production
    prompt traffic actually looks like.
    """
    weights = [1.0 / (r ** s) for r in range(1, n + 1)]
    total = sum(weights)
    out, acc = [], 0.0
    for w in weights:
        acc += w / total
        out.append(acc)
    return out


def build_pool(size: int, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    pool = []
    for i in range(size):
        topic = TOPICS[i % len(TOPICS)]
        template = TEMPLATES[rng.randrange(len(TEMPLATES))]
        # A stable discriminator keeps pool entries distinct even when topic and
        # template repeat, so the pool really has `size` unique prompts.
        pool.append(template.format(t=topic) + ("" if i < len(TOPICS) else f" (case {i})"))
    return pool


@dataclass
class Results:
    latencies_ms: list[float] = field(default_factory=list)
    statuses: dict[int, int] = field(default_factory=dict)
    cache_tiers: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    started: float = 0.0
    ended: float = 0.0

    def record(self, status: int, latency_ms: float, tier: str | None) -> None:
        self.statuses[status] = self.statuses.get(status, 0) + 1
        self.latencies_ms.append(latency_ms)
        if tier:
            self.cache_tiers[tier] = self.cache_tiers.get(tier, 0) + 1

    @property
    def count(self) -> int:
        return len(self.latencies_ms)

    def percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {}
        s = sorted(self.latencies_ms)

        def pct(p: float) -> float:
            idx = min(len(s) - 1, max(0, int(round(p / 100 * len(s) + 0.5)) - 1))
            return s[idx]

        return {
            "p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
            "max": s[-1], "mean": statistics.fmean(s),
        }


async def worker(
    client: httpx.AsyncClient,
    pool: list[str],
    args,
    results: Results,
    deadline: float,
    rng: random.Random,
    cdf: list[float],
    worker_id: int,
) -> None:
    import bisect

    novel = 0
    while time.perf_counter() < deadline:
        if rng.random() < args.unique_rate:
            # A genuinely novel prompt: never repeated, never cacheable. This
            # sets the ceiling on any achievable hit rate, which is the honest
            # way to benchmark a cache.
            novel += 1
            # Lexically varied *and* carrying a unique reference, which is what
            # per-entity production traffic looks like ("summarise case 8812").
            # The varied vocabulary keeps these from being near-duplicates of
            # each other; the reference keeps the finite vocabulary from
            # producing accidental exact repeats at high request counts.
            prompt = (
                f"Ref {worker_id}{novel}: {rng.choice(_SUBJECTS).capitalize()} "
                f"{rng.choice(_PROBLEMS)}. {rng.choice(_ASKS)}"
            )
        else:
            rank = bisect.bisect_left(cdf, rng.random())
            prompt = pool[min(rank, len(pool) - 1)]
            if rng.random() < args.paraphrase_rate:
                base = prompt.rstrip("? ").lower().replace("how do i ", "")
                prompt = rng.choice(PARAPHRASE_TEMPLATES).format(t=base)

        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "cache": not args.no_cache,
        }
        start = time.perf_counter()
        try:
            r = await client.post("/v1/chat/completions", json=payload)
            elapsed = (time.perf_counter() - start) * 1000
            results.record(r.status_code, elapsed, r.headers.get("x-gateway-cache"))
            if r.status_code >= 500 and len(results.errors) < 20:
                results.errors.append(f"{r.status_code}: {r.text[:120]}")
        except Exception as exc:  # noqa: BLE001
            elapsed = (time.perf_counter() - start) * 1000
            results.record(0, elapsed, None)
            if len(results.errors) < 20:
                results.errors.append(f"{type(exc).__name__}: {exc}")


async def fetch_stats(client: httpx.AsyncClient) -> dict:
    try:
        r = await client.get("/admin/stats")
        return r.json() if r.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        return {}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="demo-key-acme")
    ap.add_argument("--model", default="chat-default")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--zipf", type=float, default=1.2)
    ap.add_argument("--paraphrase-rate", type=float, default=0.25)
    ap.add_argument(
        "--unique-rate",
        type=float,
        default=0.40,
        help="Share of requests that are one-off prompts nobody repeats. Caps the "
             "achievable hit rate; 0.40 is a deliberately unflattering default.",
    )
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--label", default="run")
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="Send cache:false so the baseline traverses the identical code path "
             "with both cache tiers bypassed.",
    )
    args = ap.parse_args()

    pool = build_pool(args.pool)
    limits = httpx.Limits(
        max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 16
    )
    async with httpx.AsyncClient(
        base_url=args.url, headers={"X-API-Key": args.api_key}, limits=limits, timeout=60.0
    ) as client:
        print(f"-> warmup {args.warmup}s ...", flush=True)
        warm = Results()
        cdf = zipf_cdf(len(pool), args.zipf)
        await asyncio.gather(
            *[
                worker(
                    client, pool, args, warm, time.perf_counter() + args.warmup,
                    random.Random(i), cdf, i,
                )
                for i in range(min(8, args.concurrency))
            ]
        )

        before = await fetch_stats(client)
        results = Results(started=time.perf_counter())
        print(
            f"-> measuring {args.duration}s at concurrency {args.concurrency} "
            f"(pool={args.pool}, zipf={args.zipf}, paraphrase={args.paraphrase_rate})",
            flush=True,
        )
        deadline = time.perf_counter() + args.duration
        await asyncio.gather(
            *[
                worker(
                    client, pool, args, results, deadline,
                    random.Random(1000 + i), cdf, 1000 + i,
                )
                for i in range(args.concurrency)
            ]
        )
        results.ended = time.perf_counter()
        after = await fetch_stats(client)

    wall = results.ended - results.started
    pcts = results.percentiles()
    ok = results.statuses.get(200, 0)
    rps = results.count / wall if wall else 0.0

    # Server counters are cumulative since boot, so the measurement window is
    # the difference between the two snapshots. Reporting the raw totals would
    # fold warmup traffic into the result.
    def delta(section: str, key: str) -> int:
        return int((after.get(section, {}) or {}).get(key, 0) or 0) - int(
            (before.get(section, {}) or {}).get(key, 0) or 0
        )

    def tenant_delta(key: str) -> int:
        def total(snap: dict) -> int:
            return sum(
                int(t.get(key, 0) or 0)
                for t in ((snap.get("meter", {}) or {}).get("tenants", {}) or {}).values()
            )

        return total(after) - total(before)

    exact_hits = delta("cache", "exact_hits")
    semantic_hits = delta("cache", "semantic_hits")
    misses = delta("cache", "misses")
    lookups = exact_hits + semantic_hits + misses
    hit_rate = (exact_hits + semantic_hits) / lookups if lookups else 0.0

    spend = tenant_delta("cost_micros")
    saved = tenant_delta("saved_micros")
    gross = spend + saved
    cache = {
        "hit_rate": round(hit_rate, 4),
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "misses": misses,
    }

    report = {
        "label": args.label,
        "config": vars(args),
        "wall_s": round(wall, 2),
        "requests": results.count,
        "rps": round(rps, 1),
        "rpm": round(rps * 60),
        "success_rate": round(ok / results.count, 5) if results.count else 0.0,
        "statuses": results.statuses,
        "client_latency_ms": {k: round(v, 2) for k, v in pcts.items()},
        "server_latency_ms": after.get("latency_ms", {}),
        "upstream_latency_ms": after.get("upstream_latency_ms", {}),
        "cache_tiers_observed": results.cache_tiers,
        "cache_hit_rate": cache["hit_rate"],
        "cache_exact_hits": exact_hits,
        "cache_semantic_hits": semantic_hits,
        "cache_misses": misses,
        "cache_lookups_in_window": lookups,
        "spend_micros": spend,
        "avoided_micros": saved,
        "cost_reduction_pct": round(100 * saved / gross, 2) if gross else 0.0,
        "admission": {
            "shed_total": delta("admission", "shed_total"),
            "admitted_total": delta("admission", "admitted_total"),
            "wait_timeout_total": delta("admission", "wait_timeout_total"),
            "capacity": (after.get("admission", {}) or {}).get("capacity"),
        },
        "errors_sample": results.errors[:5],
        "stats_before_requests": (before.get("latency_ms", {}) or {}).get("count"),
    }

    print("\n" + "=" * 68)
    print(f"  {args.label}: {results.count} requests in {wall:.1f}s")
    print("=" * 68)
    print(f"  throughput           {rps:,.1f} req/s   ({rps * 60:,.0f} req/min)")
    print(f"  success rate         {report['success_rate'] * 100:.2f}%  {results.statuses}")
    if pcts:
        print(
            f"  client latency       p50 {pcts['p50']:.1f}  p95 {pcts['p95']:.1f}  "
            f"p99 {pcts['p99']:.1f}  max {pcts['max']:.1f} ms"
        )
    srv = report["server_latency_ms"]
    if srv:
        print(
            f"  gateway latency      p50 {srv.get('p50')}  p95 {srv.get('p95')}  "
            f"p99 {srv.get('p99')} ms"
        )
    print(
        f"  cache hit rate       {hit_rate * 100:.1f}%  "
        f"(exact {exact_hits:,}, semantic {semantic_hits:,}, miss {misses:,}"
        f" of {lookups:,} lookups)"
    )
    print(
        f"  spend                ${spend / 1e6:.4f} actual vs ${gross / 1e6:.4f} uncached "
        f"-> {report['cost_reduction_pct']:.1f}% avoided"
    )
    adm = report["admission"]
    if adm:
        print(f"  admission            shed {adm.get('shed_total')}  admitted {adm.get('admitted_total')}")
    if results.errors:
        print(f"  first errors         {results.errors[:2]}")
    print("=" * 68 + "\n")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    asyncio.run(main())
