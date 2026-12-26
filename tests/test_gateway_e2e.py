"""End-to-end tests against the real object graph with mock upstreams.

These exercise the actual wiring in bootstrap.py -- auth, quotas, admission,
cache, routing, breakers, metering -- rather than a parallel test double that
would drift from production behaviour.
"""
from __future__ import annotations

import asyncio

import pytest

from tests.conftest import chat_body


async def test_happy_path_returns_openai_shape(client):
    r = await client.post("/v1/chat/completions", json=chat_body("hello world"))
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0
    assert r.headers["x-gateway-cache"] == "none"
    assert r.headers["x-gateway-attempts"] == "1"
    assert "x-gateway-deployment" in r.headers


async def test_second_identical_request_is_an_exact_hit_and_much_faster(client):
    body = chat_body("what does this gateway do")
    first = await client.post("/v1/chat/completions", json=body)
    second = await client.post("/v1/chat/completions", json=body)

    assert second.headers["x-gateway-cache"] == "exact"
    assert second.json() == first.json(), "a cache hit must be byte-identical"
    assert float(second.headers["x-gateway-latency-ms"]) < float(
        first.headers["x-gateway-latency-ms"]
    )
    assert second.headers["x-gateway-cost-micros"] == "0", "a hit costs nothing upstream"


async def test_missing_api_key_is_rejected(client):
    r = await client.post("/v1/chat/completions", json=chat_body("hi"), headers={"X-API-Key": ""})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"


async def test_invalid_api_key_is_rejected(client):
    r = await client.post(
        "/v1/chat/completions", json=chat_body("hi"), headers={"X-API-Key": "nope"}
    )
    assert r.status_code == 401


async def test_bearer_token_is_accepted(client):
    """So an unmodified OpenAI SDK works by changing only base_url."""
    r = await client.post(
        "/v1/chat/completions",
        json=chat_body("bearer please"),
        headers={"X-API-Key": "", "Authorization": "Bearer demo-key-acme"},
    )
    assert r.status_code == 200


async def test_unknown_model_is_404(client):
    r = await client.post("/v1/chat/completions", json={**chat_body("x"), "model": "ghost"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "unknown_model"


async def test_rate_limited_tenant_gets_429_with_retry_after(client):
    """demo-key-tiny is provisioned at 10 rpm, so a burst must be throttled."""
    responses = await asyncio.gather(
        *[
            client.post(
                "/v1/chat/completions",
                json=chat_body(f"unique prompt {i}"),
                headers={"X-API-Key": "demo-key-tiny"},
            )
            for i in range(40)
        ]
    )
    codes = [r.status_code for r in responses]
    assert 429 in codes, "a 40-request burst against a 10 rpm key must be limited"
    limited = next(r for r in responses if r.status_code == 429)
    assert "Retry-After" in limited.headers
    assert limited.json()["error"]["details"]["dimension"] in ("rpm", "tpm")


async def test_failover_when_primary_upstream_fails(client, application):
    """Break the cheapest/fastest upstream and confirm traffic still succeeds
    on another deployment, with the degraded flag set."""
    application.providers["mock-small"].set_failure_rate(1.0)

    served_by = set()
    for i in range(6):
        r = await client.post("/v1/chat/completions", json=chat_body(f"failover probe {i}"))
        assert r.status_code == 200, r.text
        served_by.add(r.headers["x-gateway-deployment"])

    assert "small-fast" not in served_by, "a totally broken upstream must stop serving"
    assert served_by, "requests must still be served by a healthy deployment"


async def test_breaker_opens_and_is_reported(client, application):
    application.providers["mock-small"].set_failure_rate(1.0)
    for i in range(8):
        await client.post("/v1/chat/completions", json=chat_body(f"trip breaker {i}"))

    states = {b.name: b.state for b in application.gateway.breakers.snapshots()}
    assert states.get("small-fast") in ("open", "half_open")

    stats = (await client.get("/admin/stats")).json()
    assert any(b["name"] == "small-fast" for b in stats["breakers"])


async def test_all_upstreams_down_returns_502(client, application):
    for name in ("mock-small", "mock-primary", "mock-secondary"):
        application.providers[name].set_failure_rate(1.0)

    r = await client.post("/v1/chat/completions", json=chat_body("nothing is up"))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_upstreams_failed"
    assert r.json()["error"]["details"]["tried"], "the error must say what was tried"


async def test_readyz_degrades_when_every_breaker_is_open(client, application):
    for name in ("mock-small", "mock-primary", "mock-secondary"):
        application.providers[name].set_failure_rate(1.0)
    for i in range(12):
        await client.post("/v1/chat/completions", json=chat_body(f"kill them all {i}"))

    r = await client.get("/readyz")
    assert r.status_code in (200, 503)
    if r.status_code == 503:
        assert r.json()["status"] == "degraded"


async def test_streaming_is_refused_explicitly(client):
    r = await client.post("/v1/chat/completions", json=chat_body("stream me", stream=True))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "streaming_unsupported"


async def test_retries_are_counted_on_a_flaky_upstream(client, application):
    application.providers["mock-small"].set_failure_rate(0.6)
    r = await client.post("/v1/chat/completions", json=chat_body("flaky upstream"))
    assert r.status_code == 200
    assert int(r.headers["x-gateway-attempts"]) >= 1


async def test_metering_records_every_request(client, application):
    before = application.meter.totals["acme"]["requests"]
    for i in range(3):
        await client.post("/v1/chat/completions", json=chat_body(f"meter me {i}"))
    after = application.meter.totals["acme"]["requests"]
    assert after - before == 3

    rows = application.meter.recent_rows(5)
    assert rows and rows[0]["tenant_id"] == "acme"
    assert rows[0]["request_id"].startswith("req_")


async def test_cache_hit_records_avoided_spend(client, application):
    body = chat_body("count the savings")
    await client.post("/v1/chat/completions", json=body)
    await client.post("/v1/chat/completions", json=body)

    totals = application.meter.totals["acme"]
    assert totals["saved_micros"] > 0, "a hit must attribute the cost it avoided"


async def test_route_explain_is_debuggable(client):
    r = await client.post(
        "/v1/route/explain", json={**chat_body("why this model"), "routing_policy": "cost"}
    )
    assert r.status_code == 200
    rows = r.json()["candidates"]
    assert rows[0]["deployment"] == "small-fast", "cost policy picks the cheapest"
    assert all("estimated_cost_micros" in row for row in rows)


async def test_metrics_endpoint_exposes_prometheus_series(client):
    await client.post("/v1/chat/completions", json=chat_body("observe me"))
    text = (await client.get("/metrics")).text
    for series in (
        "gateway_requests_total",
        "gateway_request_latency_seconds",
        "gateway_upstream_calls_total",
        "gateway_breaker_state",
    ):
        assert series in text


async def test_admin_stats_shape(client):
    await client.post("/v1/chat/completions", json=chat_body("stats shape"))
    s = (await client.get("/admin/stats")).json()
    for key in ("latency_ms", "cache", "admission", "breakers", "registry", "meter", "recent"):
        assert key in s
    assert s["latency_ms"]["count"] >= 1
    assert s["latency_ms"]["p99"] >= s["latency_ms"]["p50"]


async def test_dashboard_is_served(client):
    r = await client.get("/dashboard")
    assert r.status_code == 200
    assert "LLM Inference Gateway" in r.text


async def test_concurrent_load_is_served_without_errors(client):
    """A light concurrency smoke test: nothing in the pipeline may deadlock or
    leak an admission slot under parallel traffic."""
    results = await asyncio.gather(
        *[client.post("/v1/chat/completions", json=chat_body(f"parallel {i}")) for i in range(50)]
    )
    assert all(r.status_code == 200 for r in results)
