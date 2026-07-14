"""LLM abstraction — port of internal/llm/client.go.

The core only ever calls ``complete_with_system(system, prompt) -> str``. Concrete
providers live behind this Protocol so the agent core never imports a vendor SDK.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class LLMError(Exception):
    """Base error for LLM calls (maps to the Go llm sentinel errors)."""


class AuthError(LLMError):
    """Authentication failed."""


class RequestError(LLMError):
    """Request failed / network error."""


class EmptyResponseError(LLMError):
    """Provider returned an empty completion."""


class RateLimitError(LLMError):
    """Rate limit exceeded."""


@runtime_checkable
class LLMClient(Protocol):
    """Single entry point used by the whole agent core."""

    def complete_with_system(self, system: str, prompt: str) -> str:
        """Return the assistant completion for a system+user prompt pair."""
        ...
