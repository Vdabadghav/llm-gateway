"""Routing policy: order the candidate deployments for one request.

Policies
--------
quality  - operator's declared preference order, failover only
cost     - cheapest estimated cost first
latency  - lowest observed EWMA latency first
balanced - score = normalised cost + normalised latency, tier-weighted

Only *ordering* lives here. Whether a candidate is currently usable is the
circuit breaker's business, and the caller walks this list until one is
admitted. Keeping those concerns separate is what lets a breaker trip without
any routing config change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gateway.routing.registry import Deployment

Policy = Literal["balanced", "cost", "latency", "quality"]


@dataclass(slots=True)
class RoutingContext:
    prompt_tokens: int
    max_tokens: int
    policy: Policy = "balanced"


def effective_latencies(candidates: list[Deployment]) -> list[float]:
    """Latency inputs for ranking, with cold deployments held neutral.

    A deployment that has never been called only has its configured
    placeholder latency. Ranking on that number is ranking on a guess: during
    load testing it demoted a *failing* upstream before its breaker could
    trip, because the healthy peer had a real measurement that happened to
    look better than the placeholder. Cold deployments therefore inherit the
    median of the measured ones, so routing is decided by cost and tier until
    there is evidence to decide it on latency.
    """
    measured = sorted(d.ewma_latency_ms for d in candidates if d.has_measurements)
    if not measured:
        return [0.0 for _ in candidates]
    mid = measured[len(measured) // 2]
    return [d.ewma_latency_ms if d.has_measurements else mid for d in candidates]


def _normalise(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def order_candidates(candidates: list[Deployment], ctx: RoutingContext) -> list[Deployment]:
    if len(candidates) <= 1:
        return list(candidates)

    if ctx.policy == "quality":
        return sorted(candidates, key=lambda d: (d.quality_tier, d.ewma_latency_ms))

    costs = [float(d.estimated_cost_micros(ctx.prompt_tokens, ctx.max_tokens)) for d in candidates]
    latencies = effective_latencies(candidates)

    if ctx.policy == "cost":
        return [d for _, d in sorted(zip(costs, candidates), key=lambda p: (p[0], p[1].ewma_latency_ms))]

    if ctx.policy == "latency":
        return [
            d
            for _, d in sorted(zip(latencies, candidates), key=lambda p: (p[0], p[1].quality_tier))
        ]

    # balanced
    ncost = _normalise(costs)
    nlat = _normalise(latencies)
    scored = [
        (
            0.5 * c + 0.4 * l + 0.1 * (d.quality_tier - 1) / 2,
            d,
        )
        for c, l, d in zip(ncost, nlat, candidates)
    ]
    return [d for _, d in sorted(scored, key=lambda p: p[0])]


def explain(candidates: list[Deployment], ctx: RoutingContext) -> list[dict]:
    """Returned on /v1/route/explain so a routing decision is debuggable in
    production instead of being a black box."""
    ordered = order_candidates(candidates, ctx)
    return [
        {
            "rank": i,
            "measured": d.has_measurements,
            "deployment": d.id,
            "provider": d.provider,
            "model": d.model,
            "quality_tier": d.quality_tier,
            "estimated_cost_micros": d.estimated_cost_micros(ctx.prompt_tokens, ctx.max_tokens),
            "ewma_latency_ms": round(d.ewma_latency_ms, 1),
        }
        for i, d in enumerate(ordered)
    ]
