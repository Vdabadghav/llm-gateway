# LLM Inference Gateway

A caching, rate-limiting, routing and failover proxy that sits between your
applications and LLM providers. Point any OpenAI-compatible SDK at it by
changing one base URL.

```python
client = OpenAI(base_url="http://localhost:8080/v1", api_key="demo-key-acme")
```

It exists because every team that ships more than one LLM feature ends up
rebuilding the same five things: a cache so repeated prompts are not paid for
twice, per-tenant limits so one client cannot exhaust a shared quota, failover
so a provider incident is not an outage, usage metering so the bill can be
attributed, and enough telemetry to answer "why was it slow at 14:05".

---

## Measured results

All numbers below were produced by `make bench`, `make sweep` and `make micro`
on the machine described under [Methodology](#methodology). They are
reproducible from this repo; nothing here is estimated.

### Baseline vs cached

Same build, same traffic, 30 s at concurrency 48, 50% one-off prompts. The
baseline sends `cache: false`, so it traverses the identical code path with
both cache tiers bypassed.

| Metric | Baseline (cache bypassed) | Cached (exact + semantic) |
|---|---:|---:|
| Throughput | 224.3 req/s | **254.4 req/s** |
| Requests completed | 6,768 | 7,749 |
| Success rate | 100.00% | 99.99% |
| Client p50 | 97.0 ms | 105.3 ms |
| Client p95 | 757.6 ms | **615.8 ms** |
| Client p99 | 1,433.3 ms | **1,050.1 ms** |
| Gateway-internal p50 | 60.6 ms | **39.9 ms** |
| Cache hit rate | 0.0% | **47.9%** (2,890 exact + 824 semantic) |
| Upstream spend | $0.2404 | **$0.1562** |
| Spend avoided | — | **43.2%** |
| Requests shed | 0 | 0 |

### Cache sensitivity

Hit rate is a property of the **workload**, not of the gateway, so quoting a
single number would be close to meaningless. This sweeps the share of
genuinely one-off prompts and leaves everything else fixed:

| One-off prompts in traffic | Hit rate | Exact | Semantic | Upstream calls | Spend avoided | Throughput |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 0.0% | 0 | 0 | 4,263 | 0.0% | 212 req/s |
| 80% | 16.8% | 554 | 162 | 3,553 | 14.2% | 208 req/s |
| 50% | 47.2% | 2,003 | 590 | 2,899 | 42.5% | 273 req/s |
| 20% | 78.0% | 4,549 | 1,448 | 1,691 | 74.7% | 382 req/s |

The top row is the one that matters for correctness: with no reuse in the
traffic at all, the hit rate is **0.0%**. A semantic cache that reported hits
there would be serving wrong answers.

### Cache cost, and the optimisation it motivated

The first cached run was *slower* than the baseline (216.6 vs 224.3 req/s).
Microbenchmarking found why — a semantic miss cost 0.445 ms of synchronous CPU,
0.265 ms of it embedding — so the semantic tier taxed every miss while only
paying off on hits.

The fix was to make the identity guard structural: discriminator tokens
(ticket numbers, emails, amounts) became part of the vector-store partition
key rather than a filter applied after the search. A per-entity prompt then
lands in a provably empty partition, which is detectable *before* paying to
embed it.

| | Before | After |
|---|---:|---:|
| Semantic miss, full lookup path | 0.445 ms | **0.010 ms** |
| Throughput (same workload) | 216.6 req/s | **254.4 req/s** |
| Client p99 | 1,290 ms | **1,050 ms** |
| Semantic hits in a 30 s run | 156 | **824** |

Current per-operation costs (`make micro`):

| Operation | mean | p99 |
|---|---:|---:|
| Embed one prompt (hashing, 384-d) | 0.227 ms | 0.387 ms |
| Extract discriminators (regex) | 0.012 ms | 0.027 ms |
| Exact key (canonicalise + SHA-256) | 0.002 ms | 0.003 ms |
| Cosine search, 512 vectors | 0.020 ms | 0.065 ms |
| Cosine search, 4,096 vectors | 0.250 ms | 0.580 ms |
| Full lookup, exact hit | 0.009 ms | 0.023 ms |
| Full lookup, miss | 0.010 ms | 0.027 ms |

### Semantic threshold calibration

`make calibrate` scores 23 labelled prompt pairs — paraphrases that should
hit, near-misses that must not — across thresholds:

| Threshold | False hits (no guard) | False hits (with guard) | Recall |
|---:|---:|---:|---:|
| 0.80 | 5 | 2 | 0.727 |
| 0.90 | 1 | **0** | 0.727 |
| **0.93** (default) | 1 | **0** | 0.727 |
| 0.95 | 0 | 0 | 0.727 |

Two findings drove the design:

1. **Lexical similarity ranks the wrong things highest.** "What is the capital
   of *Japan*?" scores 0.798 against the France question, and a *negated*
   version scores 0.876 — both above a true paraphrase like "What's the process
   for resetting my password?" at 0.357. Similarity alone is not a safety
   mechanism.
2. **The guard buys back a threshold band.** Without it, 0.93 still admits a
   false hit ("set a monthly spend cap of 5000" served the answer for 500, at
   0.941 similarity). With it, there are zero false hits from 0.90 up.

Recall is capped at 0.727 because the default embedder is a hashing bag of
n-grams, which cannot see that "export invoices to CSV" and "download my
invoices as a CSV file" mean the same thing. That is a deliberate default, not
an oversight — see [DESIGN.md](DESIGN.md#semantic-cache).

### Methodology

- Host: 2 vCPU container, Python 3.13, no GPU. **The load generator runs on the
  same host as the gateway**, so both compete for the same two cores; absolute
  throughput is therefore a floor, not a ceiling. Relative comparisons are run
  back to back on the same host within the same minute.
- Upstreams are `MockProvider`: log-normal latency (p50 60–180 ms, p99
  300–900 ms by deployment), configurable error injection, deterministic
  bodies. Using mocks is deliberate — provider-side variance would be larger
  than every effect being measured, and it makes the benchmark free and
  reproducible.
- Percentiles are nearest-rank over the run's samples, so a reported p99 is a
  sample that actually occurred.
- Server counters are cumulative, so each run diffs `/admin/stats` across the
  measurement window; warmup traffic is excluded.
- The handful of `ReadError`s in the cached runs (4 of 7,749) are client-side,
  from connection churn when the harness and server contend for CPU. They are
  counted as failures in the success rate above rather than discarded.

Reproduce:

```bash
make install
make bench      # baseline vs cached
make sweep      # workload sensitivity
make micro      # per-operation CPU cost
make calibrate  # threshold precision/recall
```

---

## What it does

```
                          ┌─────────────────────────────────────────┐
  client ──X-API-Key──▶   │  authenticate      key hash → tenant    │
                          │  rate limit        token bucket: RPM+TPM│
                          │  cache             exact → semantic     │ ──▶ hit, ~0.01 ms
                          │  admit             bounded concurrency  │
                          │  route             cost / latency / tier│
                          │  call              breaker + retry      │ ──▶ upstream A
                          │   └ on failure     next candidate       │ ──▶ upstream B
                          │  meter             batch → MySQL        │
                          └─────────────────────────────────────────┘
```

- **Two-tier cache.** SHA-256 exact match first (microseconds, zero false
  positives), then embedding similarity within a partition keyed by tenant,
  model, conversation prefix and identity tokens.
- **Per-key quotas** on both requests/minute and tokens/minute. Token cost is
  estimated before the call and reconciled against actual usage after it, so a
  caller that under-declares cannot cheat the limit for long.
- **Admission control.** A hard ceiling on concurrent upstream calls, a bounded
  wait queue, and fast 503 + `Retry-After` past that — shedding in ~1 ms beats
  timing out in 30 s.
- **Routing policies**: `balanced`, `cost`, `latency`, `quality`, selectable
  per request. Observed latency feeds back as an EWMA, so routing tracks how
  upstreams behave now rather than a config written months ago.
- **Circuit breaker per deployment** with a sliding failure window (a provider
  degrading to a 40% error rate never produces five failures in a row, but is
  still unusable), half-open probing, and automatic failover down the
  candidate list.
- **Retry with full jitter and a budget** capped at 10% of recent traffic, so a
  broad outage costs 1.1x load rather than 3x.
- **Usage metering** batched off the hot path into MySQL, with an hourly
  rollup so dashboards and budget checks never scan the raw table.
- **Observability**: Prometheus metrics, exact recent-window percentiles, a
  `/v1/route/explain` endpoint that shows why the router chose what it chose,
  and a dependency-free operations dashboard at `/dashboard`.

## Quick start

```bash
pip install -r requirements.txt
make run          # mock upstreams, in-memory backends, no secrets needed
```

```bash
curl -s localhost:8080/v1/chat/completions \
  -H 'X-API-Key: demo-key-acme' -H 'Content-Type: application/json' \
  -d '{"model":"chat-default","messages":[{"role":"user","content":"What is the capital of France?"}]}' \
  -D- -o /dev/null | grep -i x-gateway
```

```
x-gateway-request-id: req_6a2f1c84b0d9e377
x-gateway-cache: none
x-gateway-latency-ms: 64.8
x-gateway-attempts: 1
x-gateway-cost-micros: 26
x-gateway-deployment: small-fast
```

Send it again and `x-gateway-cache` becomes `exact` with a sub-millisecond
latency. Change the casing and it becomes `semantic` with an
`x-gateway-similarity` header.

Open <http://localhost:8080/dashboard> for live hit rate, percentiles, breaker
states, per-tenant spend and recent requests.

Full stack with MySQL and Redis, which turns on persistent metering and a cache
shared across replicas:

```bash
docker compose up --build
```

See failover and the breaker in action:

```bash
./scripts/demo_failover.sh
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible completion |
| `POST /v1/route/explain` | Why the router would choose what it chooses |
| `GET /healthz` | Liveness |
| `GET /readyz` | Readiness; 503 when every upstream breaker is open |
| `GET /metrics` | Prometheus exposition |
| `GET /admin/stats` | JSON the dashboard polls |
| `POST /admin/chaos` | Degrade a mock upstream at runtime (demo only) |
| `GET /dashboard` | Operations UI |
| `GET /docs` | OpenAPI / Swagger |

Request extensions beyond the OpenAI schema:

```jsonc
{
  "model": "chat-default",
  "messages": [{"role": "user", "content": "..."}],
  "cache": true,                 // false bypasses both cache tiers
  "routing_policy": "cost"       // balanced | cost | latency | quality
}
```

## Configuration

Every setting has a default that boots with no external dependencies. See
[.env.example](.env.example) for the annotated list. The ones that matter most:

| Variable | Default | Effect |
|---|---|---|
| `GATEWAY_SEMANTIC_THRESHOLD` | `0.93` | Similarity required for a semantic hit |
| `GATEWAY_SEMANTIC_MAX_TEMPERATURE` | `0.3` | Above this, the semantic tier is bypassed |
| `GATEWAY_MAX_CONCURRENT_UPSTREAM` | `64` | Hard ceiling on in-flight upstream calls |
| `GATEWAY_QUEUE_MAX_DEPTH` | `256` | Waiters allowed before shedding |
| `GATEWAY_RETRY_BUDGET_RATIO` | `0.1` | Retries as a share of recent traffic |
| `GATEWAY_BREAKER_FAILURE_THRESHOLD` | `5` | Failures in the window before tripping |
| `GATEWAY_CACHE_BACKEND` | `memory` | `redis` shares the cache across replicas |
| `GATEWAY_EMBEDDER` | `hash` | `sentence-transformers` for real paraphrases |

## Layout

```
gateway/
  app.py            HTTP surface, error handling, lifespan
  pipeline.py       the request pipeline, in order, in one readable function
  bootstrap.py      composition root; tests build this same object graph
  auth.py           API key hashing, tenant resolution, short-TTL cache
  ratelimit.py      token bucket (Redis Lua + in-process), quota enforcer
  queueing.py       admission control and load shedding
  metering.py       bounded buffer, batch flush, hourly rollup
  metrics.py        Prometheus series + exact-percentile reservoir
  cache/            embedder, KV + vector stores, two-tier cache layer
  routing/          deployment registry with EWMA telemetry, routing policies
  providers/        mock, OpenAI-compatible, Anthropic
  resilience/       circuit breaker, retry policy, retry budget
  dashboard/        dependency-free operations UI
sql/                schema, seed, and the analytics queries worth having ready
bench/              load generator, sweep, microbenchmark, calibration, k6, locust
tests/              74 tests; `make test` runs in ~11 s with no infrastructure
```

## Tests

```bash
make test
```

74 tests, no Docker and no network required. The suite builds the real object
graph from `bootstrap.py` with mock upstreams, rather than a parallel set of
fakes that would drift from production behaviour. Most of the cache tests are
about what must *not* be served from cache.

## Design and limitations

[DESIGN.md](DESIGN.md) covers the requirements, the alternatives considered at
each decision, what was measured, and what is deliberately missing. The short
version of the limitations: no streaming, no tool-call caching, brute-force
vector search that needs an ANN index past ~10^5 vectors per partition, and
budget enforcement that is eventually consistent by one flush interval.
