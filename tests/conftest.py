from __future__ import annotations

import os

import pytest
import pytest_asyncio

os.environ.setdefault("GATEWAY_MYSQL_ENABLED", "false")
os.environ.setdefault("GATEWAY_CACHE_BACKEND", "memory")
os.environ.setdefault("GATEWAY_RATELIMIT_BACKEND", "memory")

from gateway.bootstrap import Application  # noqa: E402
from gateway.config import Settings  # noqa: E402


@pytest.fixture
def settings() -> Settings:
    return Settings(
        mysql_enabled=False,
        cache_backend="memory",
        ratelimit_backend="memory",
        upstream_timeout_s=5.0,
        breaker_failure_threshold=3,
        breaker_window_s=5.0,
        breaker_open_s=0.2,
        retry_max_attempts=3,
        retry_base_delay_ms=1,
        meter_flush_interval_s=0.05,
    )


@pytest_asyncio.fixture
async def application(settings):
    app = Application(settings)
    await app.startup()
    try:
        yield app
    finally:
        await app.shutdown()


@pytest_asyncio.fixture
async def client(application):
    import httpx

    from gateway.app import create_app

    api = create_app(application)
    transport = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://gateway.test", headers={"X-API-Key": "demo-key-acme"}
    ) as c:
        yield c


def chat_body(prompt: str, **kwargs) -> dict:
    return {"model": "chat-default", "messages": [{"role": "user", "content": prompt}], **kwargs}
