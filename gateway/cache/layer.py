"""The two-tier response cache.

Tier 1 - exact: SHA-256 over the canonicalised request. Microseconds, zero
         false positives, catches retries, polling loops and shared prompts.
Tier 2 - semantic: embed the final user turn, cosine-search neighbours inside
         the same context namespace, serve if similarity >= threshold.

Correctness guards, because a wrong cache hit is worse than no cache:
  * namespacing by tenant, model alias and a hash of the preceding
    conversation, so a near-identical question under a different system prompt
    never matches;
  * a temperature ceiling, because a caller asking for variety must not get a
    neighbour's answer;
  * opt-out per request (`"cache": false`).
"""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from typing import Literal

import numpy as np
import orjson

from gateway.cache.embedder import Embedder
from gateway.cache.stores import KVStore, VectorEntry, VectorStore
from gateway.schemas import ChatRequest, ChatResponse

CacheTier = Literal["none", "exact", "semantic"]

# Tokens that carry an identity rather than a meaning: ticket numbers, order
# ids, dates, amounts, emails, uuids. Two prompts that differ only in one of
# these are *maximally* similar to an embedding model and *completely*
# different in what the correct answer is -- "summarise ticket 4182" must never
# be served the summary of ticket 4181. Benchmarking surfaced exactly this: a
# stream of per-ticket prompts reached an 88% "hit rate" that was almost all
# false hits. A semantic candidate is therefore rejected unless its
# discriminator set matches the query's exactly.
_DISCRIMINATOR_RE = re.compile(
    r"""(
        [\w.+-]+@[\w-]+\.[\w.]+              # email
      | \b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b   # uuid
      | \b\w*\d[\w\-/.]*                    # any token containing a digit
    )""",
    re.VERBOSE | re.IGNORECASE,
)


def discriminators(text: str) -> list[str]:
    """Identity-bearing tokens in a prompt, normalised and sorted."""
    return sorted({m.group(0).lower() for m in _DISCRIMINATOR_RE.finditer(text)})


@dataclass(slots=True)
class CacheLookup:
    tier: CacheTier
    response: ChatResponse | None = None
    similarity: float = 0.0
    lookup_ms: float = 0.0
    # Set when a candidate cleared the similarity threshold but was rejected by
    # the discriminator guard. Worth surfacing: it is the signal that callers
    # are sending per-entity prompts the semantic tier can never serve.
    rejected_by_guard: bool = False


class ResponseCache:
    def __init__(
        self,
        kv: KVStore,
        vectors: VectorStore,
        embedder: Embedder,
        *,
        exact_ttl_s: int = 3600,
        semantic_enabled: bool = True,
        semantic_ttl_s: int = 1800,
        semantic_threshold: float = 0.93,
        semantic_max_candidates: int = 512,
        semantic_max_temperature: float = 0.3,
    ) -> None:
        self._kv = kv
        self._vectors = vectors
        self._embedder = embedder
        self._exact_ttl = exact_ttl_s
        self._semantic_enabled = semantic_enabled
        self._semantic_ttl = semantic_ttl_s
        self._threshold = semantic_threshold
        self._max_candidates = semantic_max_candidates
        self._max_temperature = semantic_max_temperature

        self.stats = {
            "lookups": 0,
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "stores": 0,
            "skipped": 0,
            "guard_rejections": 0,
            "semantic_skipped_empty_partition": 0,
            "embeddings_computed": 0,
        }

    # ---- keys ----------------------------------------------------------
    @staticmethod
    def exact_key(tenant_id: str, req: ChatRequest) -> str:
        canonical = orjson.dumps(
            {
                "t": tenant_id,
                "model": req.model,
                "messages": [[m.role, m.content] for m in req.messages],
                "temperature": round(req.temperature, 4),
                "max_tokens": req.max_tokens,
            },
            option=orjson.OPT_SORT_KEYS,
        )
        return "ec:" + hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def namespace(tenant_id: str, req: ChatRequest) -> str:
        """Partition key for the vector store.

        Discriminators are part of the *key*, not a filter applied after the
        search. That makes the guard structural -- a prompt about ticket 4182
        cannot even see ticket 4181's entry -- and it buys the optimisation
        below: a per-entity prompt lands in an empty partition, which is
        detectable before paying 0.27 ms to embed it. Microbenchmarking showed
        embedding dominates the cost of a miss, so skipping it on traffic that
        could never hit is where the CPU is won.
        """
        disc = discriminators(req.prompt_text())
        disc_sig = (
            hashlib.sha256("|".join(disc).encode()).hexdigest()[:12] if disc else "nodisc"
        )
        return f"{tenant_id}:{req.model}:{req.context_signature()}:{disc_sig}"

    def cacheable(self, req: ChatRequest) -> bool:
        return req.cache and not req.stream

    def semantic_eligible(self, req: ChatRequest) -> bool:
        return (
            self._semantic_enabled
            and self.cacheable(req)
            and req.temperature <= self._max_temperature
        )

    # ---- read ----------------------------------------------------------
    async def lookup(self, tenant_id: str, req: ChatRequest) -> CacheLookup:
        if not self.cacheable(req):
            self.stats["skipped"] += 1
            return CacheLookup(tier="none")

        started = time.perf_counter()
        self.stats["lookups"] += 1

        raw = await self._kv.get(self.exact_key(tenant_id, req))
        if raw is not None:
            self.stats["exact_hits"] += 1
            return CacheLookup(
                tier="exact",
                response=_decode(raw),
                similarity=1.0,
                lookup_ms=(time.perf_counter() - started) * 1000,
            )

        if self.semantic_eligible(req):
            prompt = req.prompt_text()
            ns = self.namespace(tenant_id, req)

            # Pre-filter: an empty partition cannot produce a hit, so do not
            # pay for an embedding to discover that. This is the whole saving
            # on per-entity traffic, where every prompt is its own partition.
            if await self._vectors.size(ns) == 0:
                self.stats["semantic_skipped_empty_partition"] += 1
                self.stats["misses"] += 1
                return CacheLookup(
                    tier="none", lookup_ms=(time.perf_counter() - started) * 1000
                )

            self.stats["embeddings_computed"] += 1
            query = self._embedder.encode(prompt)
            entry, similarity = await self._vectors.search(ns, query, self._max_candidates)
            if entry is not None and similarity >= self._threshold:
                envelope = orjson.loads(entry.payload)
                if envelope.get("d", []) == discriminators(prompt):
                    self.stats["semantic_hits"] += 1
                    return CacheLookup(
                        tier="semantic",
                        response=ChatResponse(**envelope["r"]),
                        similarity=similarity,
                        lookup_ms=(time.perf_counter() - started) * 1000,
                    )
                self.stats["guard_rejections"] += 1
                self.stats["misses"] += 1
                return CacheLookup(
                    tier="none",
                    similarity=similarity,
                    rejected_by_guard=True,
                    lookup_ms=(time.perf_counter() - started) * 1000,
                )

        self.stats["misses"] += 1
        return CacheLookup(tier="none", lookup_ms=(time.perf_counter() - started) * 1000)

    # ---- write ---------------------------------------------------------
    async def store(self, tenant_id: str, req: ChatRequest, response: ChatResponse) -> None:
        if not self.cacheable(req):
            return
        prompt = req.prompt_text()
        payload = orjson.dumps({"d": discriminators(prompt), "r": response.model_dump()})
        await self._kv.set(self.exact_key(tenant_id, req), payload, self._exact_ttl)

        if self.semantic_eligible(req):
            self.stats["embeddings_computed"] += 1
            vector = self._embedder.encode(prompt)
            await self._vectors.add(
                self.namespace(tenant_id, req),
                VectorEntry(
                    key=uuid.uuid4().hex,
                    vector=vector,
                    payload=payload,
                    created_at=time.monotonic(),
                ),
                ttl_s=self._semantic_ttl,
                max_entries=self._max_candidates,
            )
        self.stats["stores"] += 1

    # ---- reporting -------------------------------------------------------
    def hit_rate(self) -> float:
        lookups = self.stats["lookups"]
        if lookups == 0:
            return 0.0
        return (self.stats["exact_hits"] + self.stats["semantic_hits"]) / lookups

    def snapshot(self) -> dict:
        return {
            **self.stats,
            "guard_rejection_rate": round(
                self.stats["guard_rejections"] / self.stats["lookups"], 4
            )
            if self.stats["lookups"]
            else 0.0,
            "hit_rate": round(self.hit_rate(), 4),
            "threshold": self._threshold,
            "semantic_enabled": self._semantic_enabled,
        }

    async def close(self) -> None:
        await self._kv.close()
        await self._vectors.close()


def _decode(raw: bytes) -> ChatResponse:
    return ChatResponse(**orjson.loads(raw)["r"])
