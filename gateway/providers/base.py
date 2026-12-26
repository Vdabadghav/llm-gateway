"""Provider abstraction.

Everything upstream-specific lives behind this interface so the routing,
caching and resilience layers never learn a vendor's name. Adding a provider
means writing one adapter, not touching the request path.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

from gateway.schemas import ChatRequest, ChatResponse


class UpstreamError(Exception):
    """Normalised upstream failure. status_code 0 means transport-level."""

    def __init__(
        self, message: str, status_code: int = 0, provider: str = "", body: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider
        self.body = body


@dataclass(slots=True)
class ProviderCall:
    response: ChatResponse
    upstream_latency_s: float


class Provider(abc.ABC):
    name: str

    @abc.abstractmethod
    async def complete(self, request: ChatRequest, model: str, timeout_s: float) -> ProviderCall:
        ...

    async def aclose(self) -> None:
        return None


def estimate_tokens(text: str) -> int:
    """Cheap pre-flight token estimate.

    Deliberately not a real tokenizer: this runs on the hot path before the
    rate-limit decision, and we only need an estimate good to ~15% to size a
    TPM charge that gets reconciled against actual usage afterwards.
    ~4 characters per token is the usual English approximation.
    """
    return max(1, (len(text) + 3) // 4)
