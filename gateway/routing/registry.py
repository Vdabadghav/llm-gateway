"""Model registry: aliases -> ordered deployment candidates.

A caller asks for a stable alias ("chat-default"). The registry maps it to one
or more concrete deployments, each with a provider, a real model name, pricing
and a quality tier. This indirection is what makes failover and cost routing
possible without the caller changing anything.

Observed latency is tracked as an EWMA per deployment and fed back into the
routing policy, so routing adapts to how upstreams are behaving right now
rather than to a static config written months ago.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Deployment:
    id: str
    provider: str
    model: str
    # Prices in micro-dollars per 1K tokens, kept as ints to avoid float drift
    # when summing millions of rows for a bill.
    price_in_micros_per_1k: int
    price_out_micros_per_1k: int
    quality_tier: int = 2  # 1 = best, 3 = cheapest
    max_tokens: int = 8192
    enabled: bool = True

    # Live telemetry
    ewma_latency_ms: float = 500.0
    ewma_alpha: float = 0.2
    calls: int = 0
    failures: int = 0
    last_used_at: float = 0.0

    def observe_latency(self, latency_ms: float) -> None:
        if self.calls == 0:
            # Seed from the first real measurement instead of blending it with
            # the configured placeholder, which would otherwise take ~20 calls
            # to decay out and misrank the deployment the whole time.
            self.ewma_latency_ms = latency_ms
        else:
            self.ewma_latency_ms = (
                self.ewma_alpha * latency_ms + (1 - self.ewma_alpha) * self.ewma_latency_ms
            )
        self.calls += 1
        self.last_used_at = time.time()

    @property
    def has_measurements(self) -> bool:
        return self.calls > 0

    def observe_failure(self) -> None:
        self.failures += 1

    def cost_micros(self, prompt_tokens: int, completion_tokens: int) -> int:
        return round(
            prompt_tokens * self.price_in_micros_per_1k / 1000
            + completion_tokens * self.price_out_micros_per_1k / 1000
        )

    def estimated_cost_micros(self, prompt_tokens: int, max_tokens: int) -> int:
        return self.cost_micros(prompt_tokens, max_tokens)

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "provider": self.provider,
            "model": self.model,
            "quality_tier": self.quality_tier,
            "enabled": self.enabled,
            "ewma_latency_ms": round(self.ewma_latency_ms, 1),
            "measured": self.has_measurements,
            "calls": self.calls,
            "failures": self.failures,
            "price_in_micros_per_1k": self.price_in_micros_per_1k,
            "price_out_micros_per_1k": self.price_out_micros_per_1k,
        }


@dataclass
class ModelAlias:
    name: str
    # Order is the operator's preference; the policy may reorder it.
    deployment_ids: list[str] = field(default_factory=list)


class ModelRegistry:
    def __init__(self) -> None:
        self._deployments: dict[str, Deployment] = {}
        self._aliases: dict[str, ModelAlias] = {}

    def register(self, deployment: Deployment) -> None:
        self._deployments[deployment.id] = deployment

    def alias(self, name: str, deployment_ids: list[str]) -> None:
        missing = [d for d in deployment_ids if d not in self._deployments]
        if missing:
            raise KeyError(f"unknown deployments for alias {name}: {missing}")
        self._aliases[name] = ModelAlias(name=name, deployment_ids=list(deployment_ids))

    def get(self, deployment_id: str) -> Deployment:
        return self._deployments[deployment_id]

    def candidates(self, alias_or_model: str) -> list[Deployment]:
        """Resolve an alias; fall back to treating the string as a deployment id
        so callers can pin a specific deployment when they must."""
        alias = self._aliases.get(alias_or_model)
        if alias is not None:
            return [
                self._deployments[d] for d in alias.deployment_ids if self._deployments[d].enabled
            ]
        d = self._deployments.get(alias_or_model)
        return [d] if d is not None and d.enabled else []

    @property
    def deployments(self) -> list[Deployment]:
        return list(self._deployments.values())

    @property
    def aliases(self) -> dict[str, list[str]]:
        return {k: list(v.deployment_ids) for k, v in self._aliases.items()}

    def snapshot(self) -> dict:
        return {
            "deployments": [d.snapshot() for d in self._deployments.values()],
            "aliases": self.aliases,
        }


def default_registry() -> ModelRegistry:
    """Demo topology: one premium tier, one mid tier, one cheap fallback.

    Prices are illustrative placeholders in micro-dollars per 1K tokens; swap
    them for your contracted rates in sql/002_seed.sql.
    """
    r = ModelRegistry()
    r.register(
        Deployment(
            id="primary-large",
            provider="mock-primary",
            model="gw-large",
            price_in_micros_per_1k=3000,
            price_out_micros_per_1k=15000,
            quality_tier=1,
        )
    )
    r.register(
        Deployment(
            id="secondary-large",
            provider="mock-secondary",
            model="gw-large-alt",
            price_in_micros_per_1k=2500,
            price_out_micros_per_1k=12000,
            quality_tier=1,
        )
    )
    r.register(
        Deployment(
            id="small-fast",
            provider="mock-small",
            model="gw-small",
            price_in_micros_per_1k=250,
            price_out_micros_per_1k=1250,
            quality_tier=3,
        )
    )
    r.alias("chat-default", ["primary-large", "secondary-large", "small-fast"])
    r.alias("chat-cheap", ["small-fast"])
    return r
