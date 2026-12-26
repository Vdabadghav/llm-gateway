"""HTTP surface.

Routes
------
POST /v1/chat/completions   OpenAI-compatible completion, the hot path
POST /v1/route/explain      why the router would pick what it picks
GET  /healthz /readyz       liveness and readiness, separated on purpose
GET  /metrics               Prometheus exposition
GET  /admin/stats           JSON the dashboard polls
GET  /admin/chaos           runtime fault injection against mock upstreams
GET  /dashboard             the operations UI
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from gateway import metrics
from gateway.bootstrap import Application
from gateway.config import get_settings
from gateway.providers.mock import MockProvider
from gateway.providers.base import estimate_tokens
from gateway.routing.policy import RoutingContext, explain
from gateway.schemas import ChatRequest, GatewayError

log = logging.getLogger(__name__)
DASHBOARD_DIR = Path(__file__).parent / "dashboard"
STARTED_AT = time.time()


def create_app(application: Application | None = None) -> FastAPI:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    app_state = application or Application(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await app_state.startup()
        try:
            yield
        finally:
            await app_state.shutdown()

    api = FastAPI(
        title="LLM Inference Gateway",
        version="1.0.0",
        description=(
            "Caching, rate-limiting, routing and failover proxy for LLM APIs. "
            "Point any OpenAI-compatible SDK at this base URL."
        ),
        lifespan=lifespan,
    )
    api.state.app = app_state

    # ---------------- error handling ----------------
    @api.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        headers = {}
        if exc.body.retry_after_s is not None:
            # Integer seconds for RFC compliance, fractional for clients that
            # can use it to retry sooner than a whole second.
            headers["Retry-After"] = str(max(1, int(exc.body.retry_after_s + 0.999)))
            headers["x-retry-after-ms"] = str(int(exc.body.retry_after_s * 1000))
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.body.model_dump(exclude_none=True)},
            headers=headers,
        )

    v1 = APIRouter(prefix="/v1", tags=["inference"])

    @v1.post("/chat/completions")
    async def chat_completions(
        body: ChatRequest,
        response: Response,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None),
    ):
        raw_key = x_api_key
        if not raw_key and authorization and authorization.lower().startswith("bearer "):
            raw_key = authorization.split(" ", 1)[1]

        principal = await app_state.authenticator.authenticate(raw_key)
        if body.stream:
            raise GatewayError(
                400,
                "streaming_unsupported",
                "Streaming is not supported in v1; see DESIGN.md 'Known limitations'.",
            )

        completion, meta = await app_state.gateway.complete(principal, body)
        response.headers.update(meta.headers())
        return completion

    @v1.post("/route/explain")
    async def route_explain(
        body: ChatRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ):
        await app_state.authenticator.authenticate(x_api_key)
        candidates = app_state.registry.candidates(body.model)
        if not candidates:
            raise GatewayError(404, "unknown_model", f"No deployment serves '{body.model}'.")
        ctx = RoutingContext(
            prompt_tokens=sum(estimate_tokens(m.content) for m in body.messages),
            max_tokens=body.max_tokens,
            policy=body.routing_policy or "balanced",
        )
        return {"policy": ctx.policy, "candidates": explain(candidates, ctx)}

    api.include_router(v1)

    # ---------------- operations ----------------
    ops = APIRouter(tags=["operations"])

    @ops.get("/healthz")
    async def healthz():
        """Liveness: is the process able to serve at all."""
        return {"status": "ok", "uptime_s": round(time.time() - STARTED_AT, 1)}

    @ops.get("/readyz")
    async def readyz():
        """Readiness: should the load balancer send traffic here.

        Reports not-ready while every deployment's breaker is open, so a pod
        that cannot reach any upstream is pulled out of rotation instead of
        serving 502s.
        """
        snaps = app_state.gateway.breakers.snapshots()
        all_open = bool(snaps) and all(s.state == "open" for s in snaps)
        body = {
            "status": "degraded" if all_open else "ready",
            "breakers": [s.__dict__ for s in snaps],
        }
        return JSONResponse(body, status_code=503 if all_open else 200)

    @ops.get("/metrics")
    async def prometheus_metrics():
        adm = app_state.gateway.admission.stats()
        metrics.IN_FLIGHT.set(adm.in_flight)
        metrics.QUEUE_DEPTH.set(adm.waiting)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @ops.get("/admin/stats")
    async def admin_stats():
        gw = app_state.gateway
        adm = gw.admission.stats()
        window = app_state.settings.stats_window_s
        return {
            "generated_at": time.time(),
            "uptime_s": round(time.time() - STARTED_AT, 1),
            "latency_ms": gw.latency.percentiles(window),
            "upstream_latency_ms": gw.upstream_latency.percentiles(window),
            "cache": gw.cache.snapshot(),
            "admission": adm.__dict__,
            "retry_budget": gw.retry_budget.stats(),
            "breakers": [s.__dict__ for s in gw.breakers.snapshots()],
            "registry": gw.registry.snapshot(),
            "meter": gw.meter.snapshot(),
            "recent": gw.meter.recent_rows(40),
        }

    @ops.post("/admin/chaos")
    async def admin_chaos(
        provider: str,
        failure_rate: float = 0.0,
        latency_p50_ms: float | None = None,
        latency_p99_ms: float | None = None,
    ):
        """Degrade a mock upstream at runtime to demonstrate breaker + failover.

        Only mock providers can be degraded; this is a demo affordance, not a
        way to interfere with real traffic.
        """
        target = app_state.providers.get(provider)
        if not isinstance(target, MockProvider):
            raise GatewayError(400, "not_a_mock", f"'{provider}' is not a mock provider.")
        target.set_failure_rate(failure_rate)
        if latency_p50_ms is not None and latency_p99_ms is not None:
            target.set_latency(latency_p50_ms, latency_p99_ms)
        return {"provider": provider, "failure_rate": failure_rate}

    @ops.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(DASHBOARD_DIR / "index.html")

    @ops.get("/", include_in_schema=False)
    async def root():
        return PlainTextResponse(
            "LLM Inference Gateway\n"
            "  POST /v1/chat/completions\n"
            "  GET  /dashboard\n"
            "  GET  /metrics\n"
            "  GET  /docs\n"
        )

    api.include_router(ops)
    if DASHBOARD_DIR.exists():
        api.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
    return api


app = create_app()
