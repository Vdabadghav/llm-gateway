"""The request pipeline: one place where every concern is composed in order.

    authenticate -> rate limit -> admit -> cache -> route -> call (breaker +
    retry) -> cache store -> meter

Each stage is an independently testable object; this module only sequences
them and owns the failover walk across candidate deployments. Keeping the
sequence in one readable function is deliberate: the order of these stages is
the design, and burying it in middleware layers makes it unreviewable.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass, field

from gateway.auth import Principal
from gateway.cache.layer import CacheLookup, ResponseCache
from gateway.metering import Meter, UsageRecord
from gateway.providers.base import Provider, UpstreamError, estimate_tokens
from gateway.queueing import AdmissionController, LoadShedError
from gateway.ratelimit import QuotaEnforcer
from gateway.resilience.circuit_breaker import BreakerRegistry, CircuitOpenError
from gateway.resilience.retry import RetryBudget, RetryPolicy, is_retryable
from gateway.routing.policy import RoutingContext, order_candidates
from gateway.routing.registry import Deployment, ModelRegistry
from gateway.schemas import ChatRequest, ChatResponse, GatewayError
from gateway import metrics

log = logging.getLogger(__name__)


@dataclass
class RequestMeta:
    request_id: str
    cache_tier: str = "none"
    similarity: float = 0.0
    deployment_id: str | None = None
    provider: str | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    upstream_latency_ms: float = 0.0
    queue_wait_ms: float = 0.0
    cost_micros: int = 0
    saved_micros: int = 0
    degraded: bool = False
    tried: list[str] = field(default_factory=list)

    def headers(self) -> dict[str, str]:
        h = {
            "x-gateway-request-id": self.request_id,
            "x-gateway-cache": self.cache_tier,
            "x-gateway-latency-ms": f"{self.latency_ms:.1f}",
            "x-gateway-attempts": str(self.attempts),
            "x-gateway-cost-micros": str(self.cost_micros),
        }
        if self.deployment_id:
            h["x-gateway-deployment"] = self.deployment_id
        if self.cache_tier == "semantic":
            h["x-gateway-similarity"] = f"{self.similarity:.4f}"
        if self.degraded:
            h["x-gateway-degraded"] = "true"
        return h


class Gateway:
    def __init__(
        self,
        *,
        settings,
        registry: ModelRegistry,
        providers: dict[str, Provider],
        cache: ResponseCache,
        quotas: QuotaEnforcer,
        admission: AdmissionController,
        breakers: BreakerRegistry,
        meter: Meter,
    ) -> None:
        self._s = settings
        self.registry = registry
        self.providers = providers
        self.cache = cache
        self.quotas = quotas
        self.admission = admission
        self.breakers = breakers
        self.meter = meter

        self.retry_policy = RetryPolicy(
            max_attempts=settings.retry_max_attempts,
            base_delay_ms=settings.retry_base_delay_ms,
            max_delay_ms=settings.retry_max_delay_ms,
        )
        self.retry_budget = RetryBudget(ratio=settings.retry_budget_ratio)
        self.latency = metrics.LatencyReservoir()
        self.upstream_latency = metrics.LatencyReservoir()
        self._rng = random.Random()

    # ------------------------------------------------------------------
    async def complete(self, principal: Principal, req: ChatRequest) -> tuple[ChatResponse, RequestMeta]:
        started = time.perf_counter()
        meta = RequestMeta(request_id=f"req_{uuid.uuid4().hex[:16]}")
        prompt_tokens_est = sum(estimate_tokens(m.content) for m in req.messages)

        candidates = self.registry.candidates(req.model)
        if not candidates:
            raise GatewayError(404, "unknown_model", f"No deployment serves model '{req.model}'.")

        # Resolve the route up front so a cache hit can be priced against the
        # deployment that would actually have served it. Pricing against the
        # registry's first entry instead overstated avoided spend by ~10x in
        # the first benchmark run, because the balanced policy routes to the
        # cheap tier while the registry lists the premium tier first.
        ordered = order_candidates(
            candidates,
            RoutingContext(
                prompt_tokens=prompt_tokens_est,
                max_tokens=req.max_tokens,
                policy=req.routing_policy or "balanced",
            ),
        )

        # --- 1. quota -------------------------------------------------
        decision = await self.quotas.check(
            principal.api_key_id, principal.limits, prompt_tokens_est + req.max_tokens
        )
        if not decision.allowed:
            metrics.RATE_LIMITED.labels(dimension=decision.dimension or "rpm").inc()
            raise GatewayError(
                429,
                "rate_limited",
                f"{decision.dimension.upper()} limit of {int(decision.limit)} exceeded.",
                retry_after_s=round(decision.retry_after_s, 3),
                details={"dimension": decision.dimension, "limit": int(decision.limit)},
            )
        await self.retry_budget.record_request()

        # --- 2. cache (before admission: a hit costs no upstream slot) --
        lookup = await self.cache.lookup(principal.tenant_id, req)
        if lookup.response is not None:
            meta.cache_tier = lookup.tier
            meta.similarity = lookup.similarity
            meta.latency_ms = (time.perf_counter() - started) * 1000
            # What this call would have cost had it gone upstream: the honest
            # basis for a "cost avoided" number.
            meta.saved_micros = ordered[0].cost_micros(
                lookup.response.usage.prompt_tokens, lookup.response.usage.completion_tokens
            )
            self._finish(principal, req, meta, lookup.response, status=200)
            return lookup.response, meta

        # --- 3. admission control -------------------------------------
        try:
            async with self.admission.admit() as queue_wait_s:
                meta.queue_wait_ms = queue_wait_s * 1000
                metrics.QUEUE_WAIT.observe(queue_wait_s)
                metrics.IN_FLIGHT.set(self.admission.stats().in_flight)
                metrics.QUEUE_DEPTH.set(self.admission.stats().waiting)

                response = await self._dispatch(ordered, req, meta)
        except LoadShedError as exc:
            metrics.SHED.inc()
            meta.latency_ms = (time.perf_counter() - started) * 1000
            self._finish(principal, req, meta, None, status=503, error_code="load_shed")
            raise GatewayError(
                503,
                "load_shed",
                "Gateway is saturated; retry shortly.",
                retry_after_s=exc.retry_after_s,
                details={"queue_depth": exc.queue_depth},
            ) from None

        # --- 4. store + settle ----------------------------------------
        await self.cache.store(principal.tenant_id, req, response)

        actual_tokens = response.usage.total_tokens
        estimated = prompt_tokens_est + req.max_tokens
        await self.quotas.settle(principal.api_key_id, principal.limits, actual_tokens - estimated)

        meta.latency_ms = (time.perf_counter() - started) * 1000
        self._finish(principal, req, meta, response, status=200)
        return response, meta

    # ------------------------------------------------------------------
    async def _dispatch(
        self, ordered: list[Deployment], req: ChatRequest, meta: RequestMeta
    ) -> ChatResponse:
        """Walk the ordered candidates; retry transient failures within a
        candidate, fail over to the next candidate when it is unusable."""
        last_error: Exception | None = None

        for position, deployment in enumerate(ordered):
            breaker = self.breakers.get(deployment.id)
            if not await breaker.allow():
                metrics.publish_breaker_state(deployment.id, breaker.state.value)
                meta.tried.append(f"{deployment.id}:breaker_open")
                last_error = CircuitOpenError(deployment.id, breaker.snapshot().retry_after_s)
                continue

            provider = self.providers.get(deployment.provider)
            if provider is None:
                meta.tried.append(f"{deployment.id}:no_provider")
                continue

            try:
                response = await self._call_with_retry(provider, req, deployment, meta)
            except Exception as exc:  # noqa: BLE001 - normalised below
                await breaker.record(False)
                metrics.publish_breaker_state(deployment.id, breaker.state.value)
                deployment.observe_failure()
                metrics.UPSTREAM_CALLS.labels(deployment=deployment.id, outcome="failure").inc()
                meta.tried.append(f"{deployment.id}:{type(exc).__name__}")
                last_error = exc
                continue

            await breaker.record(True)
            metrics.publish_breaker_state(deployment.id, breaker.state.value)
            metrics.UPSTREAM_CALLS.labels(deployment=deployment.id, outcome="success").inc()
            meta.deployment_id = deployment.id
            meta.provider = deployment.provider
            meta.degraded = position > 0
            meta.cost_micros = deployment.cost_micros(
                response.usage.prompt_tokens, response.usage.completion_tokens
            )
            return response

        raise GatewayError(
            502,
            "all_upstreams_failed",
            "Every candidate deployment is unavailable.",
            details={"tried": meta.tried, "last_error": str(last_error) if last_error else None},
        )

    async def _call_with_retry(
        self, provider: Provider, req: ChatRequest, deployment: Deployment, meta: RequestMeta
    ) -> ChatResponse:
        attempt = 0
        while True:
            attempt += 1
            meta.attempts += 1
            try:
                call = await provider.complete(req, deployment.model, self._s.upstream_timeout_s)
            except Exception as exc:  # noqa: BLE001
                if attempt >= self.retry_policy.max_attempts or not is_retryable(exc):
                    raise
                if not await self.retry_budget.try_consume():
                    # Budget exhausted: fail fast so failover can try another
                    # deployment instead of amplifying load on this one.
                    log.warning("retry budget exhausted for %s", deployment.id)
                    raise
                await asyncio.sleep(self.retry_policy.delay_for(attempt, self._rng))
                continue

            latency_ms = call.upstream_latency_s * 1000
            deployment.observe_latency(latency_ms)
            meta.upstream_latency_ms = latency_ms
            self.upstream_latency.observe(latency_ms)
            metrics.UPSTREAM_LATENCY.labels(deployment=deployment.id).observe(call.upstream_latency_s)
            return call.response

    # ------------------------------------------------------------------
    def _finish(
        self,
        principal: Principal,
        req: ChatRequest,
        meta: RequestMeta,
        response: ChatResponse | None,
        status: int,
        error_code: str | None = None,
    ) -> None:
        usage = response.usage if response is not None else None
        self.latency.observe(meta.latency_ms)
        metrics.LATENCY.labels(cache=meta.cache_tier).observe(meta.latency_ms / 1000)
        metrics.REQUESTS.labels(
            tenant=principal.tenant_id, cache=meta.cache_tier, status=str(status)
        ).inc()
        if usage is not None:
            metrics.TOKENS.labels(tenant=principal.tenant_id, kind="prompt").inc(usage.prompt_tokens)
            metrics.TOKENS.labels(tenant=principal.tenant_id, kind="completion").inc(
                usage.completion_tokens
            )
        if meta.cost_micros:
            metrics.COST_MICROS.labels(
                tenant=principal.tenant_id, deployment=meta.deployment_id or "-"
            ).inc(meta.cost_micros)
        if meta.saved_micros:
            metrics.SAVED_MICROS.labels(tenant=principal.tenant_id, tier=meta.cache_tier).inc(
                meta.saved_micros
            )

        self.meter.record(
            UsageRecord(
                request_id=meta.request_id,
                tenant_id=principal.tenant_id,
                api_key_id=principal.api_key_id,
                model_requested=req.model,
                deployment_id=meta.deployment_id,
                provider=meta.provider,
                cache_tier=meta.cache_tier,
                similarity=meta.similarity,
                status_code=status,
                error_code=error_code,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                cost_micros=meta.cost_micros,
                saved_micros=meta.saved_micros,
                latency_ms=meta.latency_ms,
                upstream_latency_ms=meta.upstream_latency_ms,
                queue_wait_ms=meta.queue_wait_ms,
                attempts=meta.attempts,
            )
        )
