# Design: LLM Inference Gateway

Status: v1, implemented and benchmarked.
Scope: a self-hosted proxy between applications and LLM provider APIs.

---

## 1. Problem

Teams shipping LLM features hit the same five problems in roughly this order:

1. The same prompts are paid for repeatedly — FAQ-shaped user questions,
   retried requests, polling loops, identical system prompts across sessions.
2. One client or one runaway loop exhausts a quota shared by everyone.
3. A provider incident becomes a product outage, because the provider is a
   single point of failure wired directly into application code.
4. Nobody can attribute the bill to a team, a feature, or a customer.
5. "It was slow yesterday afternoon" is unanswerable.

Each is usually solved once per service, inconsistently. A gateway solves them
once, at a layer every service already talks through.

### Requirements

**Functional**

- F1. Accept OpenAI-compatible chat completion requests; adopting the gateway
  must cost one base-URL change, not an SDK migration.
- F2. Serve a repeated request from cache without an upstream call.
- F3. Serve a *semantically equivalent* request from cache, with a correctness
  guarantee strong enough that it is safe to leave on by default.
- F4. Enforce per-key limits on both requests/minute and tokens/minute.
- F5. Route across multiple providers and models by cost, latency or quality,
  and fail over automatically when one is unavailable.
- F6. Record per-request usage and cost attributable to a tenant.
- F7. Expose metrics, health and readiness suitable for an orchestrator and a
  monitoring stack.

**Non-functional**

- N1. Gateway-added latency on a cache hit under 5 ms p99. *(Measured: 0.027 ms.)*
- N2. Gateway-added latency on a miss under 10 ms p99, excluding upstream time.
  *(Measured: 0.027 ms for the cache path; total overhead is dominated by it.)*
- N3. No single request may consume unbounded gateway resources; saturation
  must shed, not queue indefinitely.
- N4. Serving must not depend on MySQL being reachable.
- N5. A false cache hit — serving a stored answer for a materially different
  question — is a correctness bug, not a tuning preference, and is treated with
  the same severity as returning the wrong tenant's data.
- N6. The whole system must run locally with no credentials, so tests and
  benchmarks are free and reproducible.

### Non-goals

Streaming responses, tool/function-call caching, prompt templating or
management, fine-tuning orchestration, a vector database for RAG, and
multi-region replication. Each would be a larger project than this one; §8
says what it would take to add streaming, the most frequently requested.

---

## 2. Request path

Composed in one readable function in `gateway/pipeline.py`. The order *is* the
design, so it is deliberately not scattered across middleware layers.

```
authenticate → rate limit → cache lookup → admit → route → call → store → meter
```

Three orderings are load-bearing:

- **Cache before admission control.** A hit consumes no upstream slot, so it
  must not queue behind traffic waiting for one. This is why hit latency stays
  at 0.01 ms even while the gateway is saturated.
- **Rate limit before cache.** A limit is a contract about request volume, not
  about upstream cost. Letting cached traffic bypass it would mean a client
  could issue unlimited requests as long as they repeat, which breaks the
  gateway's own capacity planning.
- **Route before cache lookup.** Not for the lookup itself, but so a hit can be
  priced against the deployment that *would* have served it. See §6.3.

---

## 3. Decisions

### 3.1 Two-tier cache

| Option | Verdict |
|---|---|
| Exact match only | Rejected alone: misses trivial variation (casing, trailing whitespace, a question mark) that is extremely common in real traffic |
| Semantic only | Rejected: pays an embedding on every lookup including the exact repeats that dominate, and gives up the zero-false-positive guarantee for the easy case |
| **Exact, then semantic** | **Chosen** |

The tiers have opposite cost profiles, which is why both earn their place: an
exact hit costs 0.009 ms and cannot be wrong; a semantic hit costs ~0.25 ms and
can be wrong. Checking the cheap, safe tier first means the expensive tier only
runs on traffic the cheap one could not serve. In the benchmark at 20% one-off
traffic, exact hits outnumbered semantic hits 3:1 — most "semantic" traffic is
actually exact traffic.

### 3.2 Making the semantic cache safe

This is the decision the rest of the cache design serves. A semantic cache has
one dangerous failure mode: serving a stored answer to a question that is not
the same question. Four mechanisms, in order of how much they contribute:

**(a) Partition by identity, not just by tenant.** The vector store is keyed by
`tenant : model : hash(conversation prefix) : hash(identity tokens)`.

- *Tenant* prevents cross-customer leakage.
- *Conversation prefix* prevents "What is the capital of France?" under a
  system prompt saying "answer only in French" from matching the same question
  without it. Same question, different correct answer.
- *Identity tokens* — numbers, emails, UUIDs, amounts, dates — are the
  important one. "Summarise ticket 4182" and "summarise ticket 4181" are ~0.90
  similar to any embedding model and have completely unrelated correct answers.
  Benchmarking found this the hard way (§6.1).

Partitioning rather than post-filtering makes the guarantee structural: a
prompt about ticket 4182 cannot see ticket 4181's entry at all. It also enables
the optimisation in §6.2, because an unseen entity lands in a provably empty
partition.

**(b) A calibrated threshold.** 0.93 default, chosen from the sweep in
`bench/calibrate_semantic_cache.py` rather than picked as a round number. The
calibration is a committed artifact and re-runnable after any change to the
embedder.

**(c) A temperature ceiling.** Above `temperature = 0.3` the semantic tier is
bypassed entirely. A caller asking for variety is asking for a *fresh*
generation; serving a neighbour's answer is wrong even when it is a perfect
paraphrase match.

**(d) A per-request opt-out.** `"cache": false`. Some prompts are
time-sensitive in ways the gateway cannot infer ("what's my balance right
now"), and the caller knows.

Deliberately *not* used as a safety mechanism: similarity alone. The
calibration shows why — against "What is the capital of France?", the *Japan*
variant scores 0.798 and a *negated* variant scores 0.876, both well above true
paraphrases scoring 0.36–0.78. Ranking by lexical overlap puts the most
dangerous candidates near the top.

### 3.3 Embedder: hashing by default

The default is a hashing bag of word and character n-grams with signed
collisions, L2-normalised, 384 dimensions, no model download and no GPU.

- **Why default:** it makes `make test`, `make bench` and CI free, offline and
  deterministic. A cache whose behaviour cannot be tested without downloading a
  model is a cache nobody tests.
- **What it costs:** recall of 0.727 on the calibration set. It cannot see that
  "export invoices to CSV" and "download my invoices as a CSV file" are the
  same request (0.362 similarity). Real paraphrase recall needs a trained
  sentence encoder.
- **Mitigation:** `Embedder` is a two-method interface and
  `GATEWAY_EMBEDDER=sentence-transformers` swaps in MiniLM. The threshold must
  be re-calibrated after the swap — the sweep exists for exactly that.
- **Determinism:** hashed with BLAKE2b rather than Python's `hash()`, whose
  per-process salt would silently invalidate every cached vector on restart.

### 3.4 Rate limiting: token bucket in Lua

| Option | Verdict |
|---|---|
| Fixed window counter | Rejected: permits a 2x burst across the window boundary |
| Sliding window log | Rejected: memory grows with traffic, and the hot keys are exactly the heaviest |
| Leaky bucket (queue) | Rejected: shapes traffic by delaying it, but a client wants a fast 429 rather than a slow 200 |
| **Token bucket** | **Chosen**: O(1) state per key, burst and sustained rate expressed independently |

Implemented twice against the same arithmetic: an in-process version behind an
`asyncio.Lock` (single replica, tests) and a Redis version where the entire
read-modify-write happens inside one Lua script. The Lua matters — with the
read and write as separate round-trips, N replicas interleave and over-admit by
up to N× under exactly the burst the limit exists to stop. A unit test fires
200 concurrent acquisitions against a burst of 20 and asserts exactly 20 pass.

**Two dimensions.** RPM protects the gateway; TPM protects the upstream quota
and the bill. They are genuinely different: 10 requests of 100k tokens and
10,000 requests of 100 tokens stress opposite things.

**Estimate then settle.** Completion length is unknown before the call, so TPM
is charged `prompt + max_tokens` up front and reconciled against actual usage
afterwards. Charging only the estimate would let a caller set `max_tokens:
100000` and never pay for it; charging only afterwards would let a burst of
huge requests all pass the check before any of them reported usage.

### 3.5 Admission control: shed fast

A hard semaphore ceiling on concurrent upstream calls, a bounded wait queue,
and an immediate 503 + `Retry-After` beyond it.

Without this, an upstream slowdown has a predictable shape: in-flight requests
grow without bound, memory grows with them, every client's p99 climbs, and the
gateway dies alongside the upstream it was supposed to insulate against.

Shedding in ~1 ms is kinder than timing out in 30 s. A client that gets a fast
503 can fail over, retry against another region, or degrade; a client that gets
a 504 after 30 s has spent its own latency budget to learn the same thing. A
test asserts the shed path returns in under 50 ms while the gateway is
saturated.

One subtlety found while testing: the depth check must only apply to requests
that would actually *wait*. Checking it unconditionally made
`queue_max_depth=0` mean "never serve" rather than "never queue".

### 3.6 Circuit breaker: sliding window

Consecutive-failure counting was rejected because it misses the most common
real degradation. A provider at a 40% error rate never produces five failures
in a row, but it is unusable; the window counts failures over 30 s regardless
of the successes interleaved with them. There is a test for precisely this
pattern.

Half-open admits at most `half_open_max` probes, so a recovering upstream gets
a trickle rather than the full retry flood that would knock it back over. A
successful probe clears the window as well as closing the breaker — otherwise
the stale failures that tripped it immediately trip it again.

Breaker state is exported as a Prometheus gauge and drives `/readyz`: a replica
whose breakers are all open reports 503 and is pulled from rotation, rather
than continuing to serve 502s.

### 3.7 Retry: full jitter and a budget

Delay is `uniform(0, base · 2^attempt)` — full jitter, not plain exponential
backoff. Synchronised clients retrying after identical delays recreate the
spike that caused the first failure.

Only transient conditions are retried (408, 409, 425, 429, 5xx, transport
errors, timeouts). A 400 or 401 fails identically on the next attempt, so
retrying it only burns latency and budget.

The **retry budget** is the part most implementations omit. Per-request retry
limits are fine in isolation and catastrophic in aggregate: when an upstream is
failing broadly, every request retries, and load triples at the moment the
upstream can least absorb it. Retries are therefore capped at 10% of recent
traffic, with a small floor so low-volume traffic can still retry at all. A
total outage costs 1.1x load, not 3x. When the budget is exhausted the request
fails fast so *failover* can try another deployment — the better response to a
broadly failing upstream than waiting on it.

### 3.8 Routing

Aliases ("chat-default") map to an ordered list of concrete deployments. The
indirection is what makes failover and cost routing possible without callers
changing anything.

Policies: `quality` (operator's declared order), `cost` (cheapest estimated
first), `latency` (lowest observed EWMA), `balanced` (0.5·cost + 0.4·latency +
0.1·tier, on min-max normalised inputs). Per request, so a batch job can ask
for `cost` and an interactive path for `latency`.

Latency is measured, not configured: an EWMA (α=0.2) updated from every call,
so routing tracks current behaviour. §6.4 describes the cold-start bug this
created and the fix.

Ordering lives in the policy; *availability* lives in the breaker. Keeping them
separate is what lets an upstream fall out of rotation with no routing config
change at all — the dispatcher simply walks to the next candidate.

### 3.9 Metering: never on the hot path

Finished requests go into a bounded in-process queue; a background task flushes
them with `executemany` on an interval or when the batch fills, and upserts the
hourly rollup in the same flush.

The queue is bounded **on purpose**. If MySQL is down, metering rows are
dropped and the drops are counted. Losing billing granularity for a few minutes
is recoverable; being OOM-killed because a buffer grew unbounded is not. This
is requirement N4 made concrete: serving does not depend on MySQL.

In-memory aggregates are maintained alongside, so `/admin/stats` and the
dashboard work with MySQL disabled entirely.

### 3.10 Schema

- **Money as integer micro-dollars.** Summing millions of `FLOAT` rows for an
  invoice accumulates error; integers do not.
- **`requests` partitioned by month.** Retention becomes `DROP PARTITION`
  rather than a `DELETE` that locks the table for hours.
- **Hourly rollups via `INSERT … ON DUPLICATE KEY UPDATE`.** Dashboards and
  budget checks read O(hours), not O(requests).
- **Keys stored as SHA-256 with an 8-character prefix retained**, so operators
  can identify a key in the UI without the stored value being usable — the
  pattern GitHub and Stripe use.
- **Every request-path table indexed on `(tenant_id, created_at)`**, because
  every real query is "this tenant, this period".

`sql/003_analytics_queries.sql` keeps the five queries worth having ready
before an incident: cache effectiveness and spend avoided per tenant, latency
percentiles per deployment, tenants near their budget, failover rate by hour,
and retry amplification.

---

## 4. Failure modes

| Failure | Behaviour |
|---|---|
| One upstream returns errors | Breaker trips after 5 failures in 30 s; traffic fails over to the next candidate; `x-gateway-degraded: true` |
| One upstream is slow | EWMA rises, routing demotes it; admission control caps the damage to in-flight requests |
| All upstreams down | 502 with the list of what was tried; `/readyz` reports 503 so the replica leaves rotation |
| Redis down (`redis` backends) | Cache lookups and rate-limit checks fail. **Known gap**: currently surfaces as a 500. Should fail *open* for the cache (serve uncached) and fail *closed* for limits. See §7 |
| MySQL down | Serving is unaffected; metering rows buffer and then drop with a counter; auth falls back to its short-TTL cache until entries expire |
| Traffic exceeds capacity | Bounded queue, then fast 503 + `Retry-After` |
| Client floods one key | 429 on RPM or TPM, with the offending dimension named in the error body |
| Upstream returns a huge completion | TPM settle charges the overage, so the next request from that key is throttled |

---

## 5. What was measured, and what it changed

The benchmark was not a victory lap; it changed the design four times.

### 5.1 The cache was reporting false hits as successes

The first realistic run reported an 88.6% hit rate. Inspection showed most
"novel" prompts in the generator differed only by a ticket number, and the
semantic tier was matching them to each other — confidently serving ticket
4182's request with ticket 4181's answer.

Two fixes, one on each side. The harness now generates lexically distinct
novel prompts (verified: max pairwise similarity 0.834 over 780 pairs, against
a 0.93 threshold). The *gateway* gained the identity-token guard, which is the
more important of the two, because the harness bug was a faithful simulation of
real per-entity traffic.

### 5.2 The semantic cache cost more than it saved

With the guard as a post-search filter, the cached run was *slower* than the
cache-bypassed baseline: 216.6 vs 224.3 req/s, p99 1,290 ms vs 1,433 ms but p50
*worse* at 118 ms vs 97 ms. Microbenchmarking isolated it: a semantic miss cost
0.445 ms of synchronous CPU, 0.265 ms of it embedding. The semantic tier taxed
every miss and only paid off on hits, and on a 2-core host that tax came
straight off throughput.

Moving the guard from a post-filter to the *partition key* let an empty
partition be detected before embedding. The miss path went 0.445 ms → 0.010 ms
(44x), throughput 216.6 → 254.4 req/s, and semantic hits in a 30 s run 156 →
824, because lookups stopped being wasted on partitions that could never match.

The general lesson is in the numbers: the cache's own CPU is a first-order cost
once upstream latency is amortised, and "add a semantic cache" is not
unconditionally a win.

### 5.3 Avoided spend was overstated roughly 10x

"Spend avoided" was priced against `candidates[0]` — the registry's first
entry, the premium tier. But the balanced policy routes most traffic to the
cheap tier, so hits were credited with savings that would never have been
incurred. The first run claimed 99.9% avoided on a $6.23 gross that was
fiction.

Fixed by resolving the route *before* the cache lookup and pricing the hit
against the deployment that would actually have served it. The honest figure at
the same operating point is 43.2%.

### 5.4 Cold deployments were ranked on a fabricated latency

A failing upstream stopped receiving traffic before its breaker could trip, and
the breaker test failed as a result. The cause: a deployment that has never
been called only has its *configured placeholder* latency (500 ms), and the
balanced policy was ranking on it. A healthy peer with one real measurement
(436 ms) outranked it on a number that was never observed.

Two fixes: the first real measurement now replaces the placeholder instead of
blending with it (which previously took ~20 calls to decay out), and cold
deployments inherit the median of the measured ones, so routing is decided on
cost and tier until there is evidence to decide it on latency.

---

## 6. Security

- API keys are stored only as SHA-256 hashes; the raw key is shown once at
  creation and never persisted.
- Cache partitions are tenant-scoped; a cross-tenant hit is tested for
  explicitly.
- Upstream credentials come from the environment, never from the database or
  from client requests.
- `/admin/chaos` degrades only `MockProvider` instances; it cannot touch a real
  upstream.
- The container runs as a non-root user with no compiler in the runtime image.
- **Known gaps**: `/admin/*` is unauthenticated (an `admin_api_key` setting
  exists but is not yet enforced) and should be network-restricted; there is no
  per-request payload size cap; prompts are not redacted before being written
  to the cache, which matters if the Redis instance has a weaker data
  classification than the application.

---

## 7. Known limitations

1. **No streaming.** `stream: true` is rejected explicitly rather than silently
   ignored. Streaming breaks the current response model in three places: a
   streamed response cannot be cached until it completes, token accounting
   arrives incrementally, and failover mid-stream is not transparent to the
   client. The shape of the fix is to proxy the SSE stream while buffering it,
   and write to cache only on a clean `[DONE]`.
2. **No tool-call caching.** Requests with tool definitions bypass the semantic
   tier entirely, because equivalence would have to account for the tool schema
   and the model's choice of call, not just the prompt text.
3. **Brute-force vector search.** Exact cosine over ≤512 vectors per partition
   is 0.020 ms, which is free next to any upstream call. At ~10^5 vectors per
   partition it is not: 4,096 vectors already costs 0.250 ms. The replacement is
   an ANN index (HNSW, Redis vector sets, or pgvector) behind the existing
   `VectorStore` interface — `search` is the only method that changes.
4. **Budget enforcement is eventually consistent**, bounded by one flush
   interval (1 s default). A tenant can overspend by up to one interval's
   traffic. Hard enforcement needs a Redis counter on the hot path, which trades
   a round-trip per request for it.
5. **Redis failure is not handled gracefully** (§4). The cache should fail open
   and the limiter should fail closed; today both surface as a 500.
6. **Semantic recall is weak with the default embedder** (0.727), by choice.
   §3.3.
7. **In-process rate limiting is per-replica.** Running N replicas with
   `ratelimit_backend=memory` enforces N× the intended limit. The Redis backend
   exists for this and is what `docker compose` configures.
8. **Benchmarks run the load generator on the same host as the gateway**, so
   absolute throughput understates what the gateway can do. Relative
   comparisons are sound; absolute numbers are a floor.

---

## 8. Scaling path

| Scale | What breaks first | Change |
|---|---|---|
| 10× traffic | Single replica CPU, dominated by embedding on misses | Horizontal replicas behind a load balancer; switch cache and rate limiting to the Redis backends so state is shared rather than N-way duplicated |
| 100× traffic | Brute-force vector search; MySQL write volume from `requests` | ANN index behind `VectorStore`; move raw request rows to a column store or an object-store log and keep only rollups in MySQL |
| Many tenants | Per-partition candidate caps mean a long-tail tenant never warms its cache | Per-tenant cache budgets with LRU eviction weighted by observed hit rate |
| Multi-region | Cross-region Redis latency exceeds the cache's own cost | Region-local cache and limiter, async rollup replication, accept per-region limit enforcement |
| Real paraphrase recall | Hashing embedder's 0.727 recall | MiniLM behind the existing interface, run off the event loop in a thread pool or a sidecar, and re-calibrate the threshold |

---

## 9. What I would do differently

- **Benchmark earlier.** Three of the four findings in §5 were waiting in the
  first realistic load test, and two of them were correctness bugs, not
  performance problems. Writing the load generator before the cache would have
  surfaced them before the cache was built around the wrong assumption.
- **Treat the traffic model as a tested artifact.** The 99% and 88% hit rates
  were both generator artifacts that looked like results. The generator now has
  an asserted property — novel prompts must be mutually dissimilar — and that
  assertion should have existed from the first run.
- **Make failure injection a first-class input, not an admin endpoint.** The
  chaos hook was added to debug the breaker and is useful enough that latency
  and error profiles should be part of the benchmark matrix rather than
  something poked by hand.
