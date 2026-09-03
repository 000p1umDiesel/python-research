"""OpenAI-compatible LLM client.

Replaces the Go gigachat/openrouter providers with a single adapter that talks to
any OpenAI-compatible endpoint (OpenAI, OpenRouter, local vLLM, etc). base_url,
api_key and model come only from configuration/environment — no vendor is hardcoded.
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import (
    AuthError,
    EmptyResponseError,
    LLMError,
    RateLimitError,
    RequestError,
)

logger = logging.getLogger("llm.openai")


class OpenAIClient:
    """Thin wrapper over the official ``openai`` SDK (chat completions)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.3,
        timeout: float = 300.0,
        max_retries: int = 2,
    ) -> None:
        # Imported lazily so the rest of the app (and the mock provider) works
        # even if the openai package is not installed.
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise LLMError(
                "openai package is not installed — run `pip install openai`"
            ) from exc

        self._model = model
        self._temperature = temperature
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )

    def complete_with_system(self, system: str, prompt: str) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors
            raise _classify(exc) from exc

        if not resp.choices:
            raise EmptyResponseError("no choices returned")

        content: Optional[str] = resp.choices[0].message.content
        if not content or not content.strip():
            raise EmptyResponseError("empty completion content")

        return content


def _classify(exc: Exception) -> LLMError:
    """Best-effort mapping of openai SDK exceptions onto our error types."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "authentication" in name or "unauthorized" in text or "401" in text:
        return AuthError(str(exc))
    if "ratelimit" in name or "rate limit" in text or "429" in text:
        return RateLimitError(str(exc))
    return RequestError(_with_cause(exc))


def _with_cause(exc: Exception) -> str:
    """Сообщение об ошибке вместе с первопричиной.

    SDK схлопывает любой сетевой сбой в APIConnectionError("Connection error."),
    поэтому по логу не отличить обрыв соединения сервером от отказа TLS или
    таймаута чтения. Настоящая причина лежит в __cause__ — разворачиваем цепочку.
    """
    parts = [str(exc) or type(exc).__name__]
    cause = exc.__cause__ or exc.__context__
    depth = 0
    while cause is not None and depth < 3:
        parts.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
        depth += 1
    return " <- ".join(p for p in parts if p.strip())
