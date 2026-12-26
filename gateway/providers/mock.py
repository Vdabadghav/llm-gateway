"""Deterministic mock upstream with injectable latency and failures.

This is what makes the benchmark reproducible and free: load tests exercise the
real gateway code path (auth, limits, admission, cache, routing, breakers,
metering) against an upstream whose latency distribution and error rate we
control, instead of against a paid API whose variance would swamp the signal.
"""
from __future__ import annotations

import asyncio
import hashlib
import random
import time
import uuid

from gateway.providers.base import Provider, ProviderCall, UpstreamError, estimate_tokens
from gateway.schemas import ChatChoice, ChatRequest, ChatResponse, Message, Usage


class MockProvider(Provider):
    def __init__(
        self,
        name: str = "mock",
        latency_p50_ms: float = 120.0,
        latency_p99_ms: float = 600.0,
        failure_rate: float = 0.0,
        failure_status: int = 503,
        seed: int | None = None,
    ) -> None:
        self.name = name
        self._p50 = latency_p50_ms / 1000.0
        self._p99 = latency_p99_ms / 1000.0
        self._failure_rate = failure_rate
        self._failure_status = failure_status
        self._rng = random.Random(seed)
        self.calls = 0

    # Runtime knobs so a test or a chaos script can degrade the upstream
    # mid-run and watch the breaker react.
    def set_failure_rate(self, rate: float) -> None:
        self._failure_rate = max(0.0, min(1.0, rate))

    def set_latency(self, p50_ms: float, p99_ms: float) -> None:
        self._p50 = p50_ms / 1000.0
        self._p99 = p99_ms / 1000.0

    def _sample_latency(self) -> float:
        # Log-normal-ish: most calls near p50 with a heavy right tail, which is
        # how real inference latency actually behaves.
        u = self._rng.random()
        if u < 0.99:
            spread = self._rng.uniform(0.6, 1.4)
            return self._p50 * spread
        return self._rng.uniform(self._p99 * 0.8, self._p99 * 1.6)

    async def complete(self, request: ChatRequest, model: str, timeout_s: float) -> ProviderCall:
        self.calls += 1
        started = time.perf_counter()
        latency = self._sample_latency()

        if latency > timeout_s:
            await asyncio.sleep(timeout_s)
            raise asyncio.TimeoutError(f"{self.name} exceeded {timeout_s}s")

        await asyncio.sleep(latency)

        if self._failure_rate > 0 and self._rng.random() < self._failure_rate:
            raise UpstreamError(
                f"{self.name} injected failure",
                status_code=self._failure_status,
                provider=self.name,
            )

        prompt = request.prompt_text()
        prompt_tokens = sum(estimate_tokens(m.content) for m in request.messages)
        # Deterministic body so cache correctness is checkable: the same prompt
        # always produces the same answer from the same model.
        digest = hashlib.sha256(f"{model}:{prompt}".encode()).hexdigest()[:12]
        text = f"[{model}] response to {prompt[:60]!r} (sig {digest})"
        completion_tokens = min(request.max_tokens, estimate_tokens(text))

        return ProviderCall(
            response=ChatResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:16]}",
                created=int(time.time()),
                model=model,
                choices=[
                    ChatChoice(message=Message(role="assistant", content=text), finish_reason="stop")
                ],
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            ),
            upstream_latency_s=time.perf_counter() - started,
        )
