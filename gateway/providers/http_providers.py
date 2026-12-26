"""Real upstream adapters: any OpenAI-compatible endpoint, and Anthropic.

Both share one httpx.AsyncClient per provider so TCP and TLS handshakes are
amortised across requests; connection setup would otherwise dominate latency
for short completions.
"""
from __future__ import annotations

import time
import uuid

import httpx

from gateway.providers.base import Provider, ProviderCall, UpstreamError
from gateway.schemas import ChatChoice, ChatRequest, ChatResponse, Message, Usage

_LIMITS = httpx.Limits(max_connections=200, max_keepalive_connections=50, keepalive_expiry=30.0)


class OpenAICompatibleProvider(Provider):
    """Works against OpenAI, Azure OpenAI, Together, Groq, vLLM, Ollama, etc."""

    def __init__(self, name: str, base_url: str, api_key: str, extra_headers: dict | None = None):
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                **(extra_headers or {}),
            },
            limits=_LIMITS,
        )

    async def complete(self, request: ChatRequest, model: str, timeout_s: float) -> ProviderCall:
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        started = time.perf_counter()
        try:
            r = await self._client.post("/chat/completions", json=payload, timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise UpstreamError(str(exc), status_code=0, provider=self.name) from exc

        if r.status_code >= 400:
            raise UpstreamError(
                f"{self.name} returned {r.status_code}",
                status_code=r.status_code,
                provider=self.name,
                body=r.text[:500],
            )

        data = r.json()
        usage = data.get("usage") or {}
        return ProviderCall(
            response=ChatResponse(
                id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:16]}"),
                created=data.get("created", int(time.time())),
                model=data.get("model", model),
                choices=[
                    ChatChoice(
                        index=c.get("index", i),
                        message=Message(
                            role="assistant", content=c["message"].get("content") or ""
                        ),
                        finish_reason=c.get("finish_reason") or "stop",
                    )
                    for i, c in enumerate(data.get("choices", []))
                ],
                usage=Usage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                ),
            ),
            upstream_latency_s=time.perf_counter() - started,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class AnthropicProvider(Provider):
    """Anthropic Messages API, normalised to the same response shape."""

    def __init__(self, name: str, api_key: str, base_url: str = "https://api.anthropic.com"):
        self.name = name
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            limits=_LIMITS,
        )

    async def complete(self, request: ChatRequest, model: str, timeout_s: float) -> ProviderCall:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]
        payload: dict = {
            "model": model,
            "messages": turns,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            payload["system"] = system

        started = time.perf_counter()
        try:
            r = await self._client.post("/v1/messages", json=payload, timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise UpstreamError(str(exc), status_code=0, provider=self.name) from exc

        if r.status_code >= 400:
            raise UpstreamError(
                f"{self.name} returned {r.status_code}",
                status_code=r.status_code,
                provider=self.name,
                body=r.text[:500],
            )

        data = r.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        pt = usage.get("input_tokens", 0)
        ct = usage.get("output_tokens", 0)
        return ProviderCall(
            response=ChatResponse(
                id=data.get("id", f"chatcmpl-{uuid.uuid4().hex[:16]}"),
                created=int(time.time()),
                model=data.get("model", model),
                choices=[
                    ChatChoice(
                        message=Message(role="assistant", content=text),
                        finish_reason=data.get("stop_reason") or "stop",
                    )
                ],
                usage=Usage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct),
            ),
            upstream_latency_s=time.perf_counter() - started,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
