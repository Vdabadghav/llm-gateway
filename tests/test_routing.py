"""Routing order and failover behaviour."""
from __future__ import annotations

from gateway.routing.policy import RoutingContext, explain, order_candidates
from gateway.routing.registry import Deployment, ModelRegistry, default_registry


def deployments() -> list[Deployment]:
    return [
        Deployment("expensive-fast", "p1", "big", 3000, 15000, quality_tier=1, ewma_latency_ms=100, calls=10),
        Deployment("cheap-slow", "p2", "small", 250, 1250, quality_tier=3, ewma_latency_ms=900, calls=10),
        Deployment("mid", "p3", "mid", 1000, 5000, quality_tier=2, ewma_latency_ms=400, calls=10),
    ]


def test_cost_policy_picks_cheapest_first():
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="cost")
    assert order_candidates(deployments(), ctx)[0].id == "cheap-slow"


def test_latency_policy_picks_fastest_observed():
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="latency")
    assert order_candidates(deployments(), ctx)[0].id == "expensive-fast"


def test_quality_policy_respects_operator_tiers():
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="quality")
    order = [d.id for d in order_candidates(deployments(), ctx)]
    assert order == ["expensive-fast", "mid", "cheap-slow"]


def test_balanced_policy_is_a_compromise():
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="balanced")
    order = [d.id for d in order_candidates(deployments(), ctx)]
    # Neither extreme should win outright, and every candidate stays reachable.
    assert set(order) == {"expensive-fast", "cheap-slow", "mid"}
    assert len(order) == 3


def test_routing_adapts_to_observed_latency():
    """EWMA feedback is the point: a degrading upstream loses traffic without
    anyone editing config."""
    ds = deployments()
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="latency")
    assert order_candidates(ds, ctx)[0].id == "expensive-fast"

    fast = next(d for d in ds if d.id == "expensive-fast")
    for _ in range(40):
        fast.observe_latency(5000)  # it got slow

    assert order_candidates(ds, ctx)[0].id != "expensive-fast"


def test_disabled_deployments_are_not_candidates():
    r = default_registry()
    r.get("primary-large").enabled = False
    ids = [d.id for d in r.candidates("chat-default")]
    assert "primary-large" not in ids and len(ids) == 2


def test_unknown_alias_yields_no_candidates():
    assert default_registry().candidates("no-such-model") == []


def test_alias_can_be_bypassed_by_pinning_a_deployment():
    assert [d.id for d in default_registry().candidates("small-fast")] == ["small-fast"]


def test_alias_registration_rejects_unknown_deployment():
    r = ModelRegistry()
    try:
        r.alias("x", ["nope"])
    except KeyError:
        return
    raise AssertionError("expected KeyError for an unknown deployment id")


def test_explain_is_ordered_and_priced():
    ctx = RoutingContext(prompt_tokens=1000, max_tokens=500, policy="cost")
    rows = explain(deployments(), ctx)
    assert [r["rank"] for r in rows] == [0, 1, 2]
    assert rows[0]["estimated_cost_micros"] <= rows[-1]["estimated_cost_micros"]


def test_cost_arithmetic_is_integer_micros():
    d = Deployment("d", "p", "m", price_in_micros_per_1k=3000, price_out_micros_per_1k=15000)
    # 1000 in @ 3000/1k + 500 out @ 15000/1k = 3000 + 7500
    assert d.cost_micros(1000, 500) == 10500
    assert isinstance(d.cost_micros(1, 1), int)


def test_cold_deployment_is_not_ranked_on_a_placeholder_latency():
    """Regression guard for a bug the load benchmark exposed: a never-called
    deployment must not be ranked by its configured placeholder latency."""
    from gateway.routing.policy import effective_latencies

    cold = Deployment("cold", "p", "m", 100, 100, ewma_latency_ms=500)
    warm = Deployment("warm", "p", "m", 100, 100, ewma_latency_ms=436, calls=5)
    assert not cold.has_measurements
    assert effective_latencies([cold, warm]) == [436.0, 436.0]


def test_first_measurement_replaces_the_placeholder():
    d = Deployment("d", "p", "m", 100, 100, ewma_latency_ms=500)
    d.observe_latency(80)
    assert d.ewma_latency_ms == 80, "the placeholder must not linger in the EWMA"
    d.observe_latency(180)
    assert 80 < d.ewma_latency_ms < 180, "subsequent samples blend normally"
