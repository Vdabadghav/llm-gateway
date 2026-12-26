"""Wire contracts. Deliberately OpenAI-shaped so existing SDKs can point at
the gateway by changing one base URL."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatRequest(BaseModel):
    model: str = Field(..., description="Model alias; resolved by the router to a deployment.")
    messages: list[Message] = Field(..., min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=32_000)
    stream: bool = False
    # Escape hatches for callers that know better than the router.
    cache: bool = True
    routing_policy: Literal["balanced", "cost", "latency", "quality"] | None = None

    @field_validator("messages")
    @classmethod
    def _last_must_be_user(cls, v: list[Message]) -> list[Message]:
        if v[-1].role not in ("user", "tool"):
            raise ValueError("final message must have role 'user' or 'tool'")
        return v

    def prompt_text(self) -> str:
        """The text the semantic cache embeds: the final user turn."""
        return self.messages[-1].content

    def context_signature(self) -> str:
        """Everything that must match *exactly* before a semantic hit is legal.

        Two requests may have near-identical final turns but different system
        prompts or conversation history, in which case they are not
        interchangeable. We partition the semantic cache by this signature.
        """
        import hashlib

        h = hashlib.sha256()
        for m in self.messages[:-1]:
            h.update(m.role.encode())
            h.update(b"\x00")
            h.update(m.content.encode())
            h.update(b"\x01")
        h.update(str(self.max_tokens).encode())
        return h.hexdigest()[:32]


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage


class ErrorBody(BaseModel):
    code: str
    message: str
    retry_after_s: float | None = None
    details: dict[str, Any] | None = None


class GatewayError(Exception):
    """Carries an HTTP status plus a structured body to the error handler."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retry_after_s: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = ErrorBody(
            code=code, message=message, retry_after_s=retry_after_s, details=details
        )
