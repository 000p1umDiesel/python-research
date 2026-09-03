"""Клиент GigaChat: чат и эмбеддинги за одним OAuth-токеном.

``GigaClient`` держит токен и отдаёт настроенные LangChain-объекты
(``GigaChat`` / ``GigaChatEmbeddings``). Экземпляр создаётся один на процесс и
передаётся и в ``GigaChatLLM``, и в ``rag.embeddings.GigaChatEmbedder``, чтобы
токен обновлялся в одном месте, а не дважды.

``GigaChatLLM`` — адаптер под единственный интерфейс ядра
(``llm.base.LLMClient.complete_with_system``): всё остальное приложение о
провайдере не знает.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from .base import (
    AuthError,
    EmptyResponseError,
    LLMError,
    RateLimitError,
    RequestError,
)

logger = logging.getLogger("llm.gigachat")

# Токен обновляем заранее, чтобы он не протух в полёте длинного запроса.
_TOKEN_SKEW_SEC = 60
# GigaChat обычно возвращает expires_in=1800 (30 минут).
_DEFAULT_EXPIRES_IN = 1800


class GigaClient:
    """Единый клиент: чат + эмбеддинги + управление токеном."""

    def __init__(
        self,
        base_url: str,
        oauth_url: str,
        chat_model: str = "GigaChat-3-Ultra",
        embeddings_model: str = "EmbeddingsGigaR",
        temperature: float = 0.1,
        timeout: float = 180.0,
        username: str = "",
        password: str = "",
        client_id: str = "Free-for-charge",
        scope: str = "openid",
        grant_type: str = "password",
        verify_ssl: bool = False,
    ) -> None:
        self.base_url = base_url
        self.oauth_url = oauth_url

        self.chat_model = chat_model
        self.embeddings_model = embeddings_model
        self.temperature = temperature
        self.timeout = timeout
        self.verify_ssl = verify_ssl

        self._auth_data = {
            "grant_type": grant_type,
            "scope": scope,
            "username": username,
            "client_id": client_id,
        }
        if password:
            self._auth_data["password"] = password

        self._token: Optional[str] = None
        self._token_expires_at = 0.0
        # Агенты ходят в LLM параллельно, поэтому обновление токена под замком.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # авторизация
    # ------------------------------------------------------------------ #

    def refresh_token(self) -> str:
        """Получение токена авторизации (с кэшированием до истечения)."""
        with self._lock:
            if self._token and time.time() < self._token_expires_at - _TOKEN_SKEW_SEC:
                return self._token

            try:
                from httpx import Client
            except ImportError as exc:  # pragma: no cover - защита импорта
                raise LLMError("httpx не установлен — `pip install httpx`") from exc

            try:
                with Client(verify=self.verify_ssl) as client:
                    response = client.post(
                        url=self.oauth_url, data=self._auth_data, timeout=10
                    )
                    response.raise_for_status()
                    token_data = response.json()
            except Exception as exc:  # noqa: BLE001 - нормализуем сетевые сбои
                raise _classify(exc) from exc

            token = token_data.get("access_token")
            if not token:
                raise AuthError("OAuth-ответ не содержит access_token")

            self._token = token
            # Фолбэк на 1800, если сервер не вернул поле.
            expires_in = token_data.get("expires_in") or _DEFAULT_EXPIRES_IN
            try:
                expires_in = float(expires_in)
            except (TypeError, ValueError):
                expires_in = _DEFAULT_EXPIRES_IN
            # Некоторые контуры отдают expires_in в миллисекундах.
            if expires_in > 10_000_000:
                expires_in /= 1000.0
            self._token_expires_at = time.time() + expires_in
            logger.debug("токен GigaChat обновлён, живёт %.0f с", expires_in)
            return self._token

    # ------------------------------------------------------------------ #
    # фабрики компонентов
    # ------------------------------------------------------------------ #

    def chat(self, temperature: Optional[float] = None) -> Any:
        """LangChain-клиент для диалога."""
        GigaChat = _import_gigachat("GigaChat")
        return GigaChat(
            base_url=self.base_url,
            access_token=self.refresh_token(),
            model=self.chat_model,
            temperature=temperature if temperature is not None else self.temperature,
            timeout=self.timeout,
            verify_ssl_certs=self.verify_ssl,
            profanity_check=False,
        )

    def embeddings(self) -> Any:
        """LangChain-клиент для эмбеддингов."""
        GigaChatEmbeddings = _import_gigachat("GigaChatEmbeddings")
        return GigaChatEmbeddings(
            base_url=self.base_url,
            access_token=self.refresh_token(),
            model=self.embeddings_model,
            timeout=self.timeout,
            verify_ssl_certs=self.verify_ssl,
        )


class GigaChatLLM:
    """Адаптер GigaChat под ``llm.base.LLMClient``."""

    def __init__(self, giga: GigaClient) -> None:
        self._giga = giga

    def complete_with_system(self, system: str, prompt: str) -> str:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
        except ImportError as exc:  # pragma: no cover - защита импорта
            raise LLMError(
                "langchain-core не установлен — `pip install langchain-core`"
            ) from exc

        messages = [SystemMessage(content=system), HumanMessage(content=prompt)]
        try:
            response = self._giga.chat().invoke(messages)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - нормализуем ошибки SDK
            raise _classify(exc) from exc

        content = getattr(response, "content", "")
        if isinstance(content, list):
            # Мультимодальный ответ: склеиваем текстовые части.
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        if not content or not str(content).strip():
            raise EmptyResponseError("пустой ответ GigaChat")
        return str(content)


def _import_gigachat(name: str) -> Any:
    """Ленивый импорт: без langchain_gigachat работает mock-провайдер."""
    try:
        import langchain_gigachat
    except ImportError as exc:  # pragma: no cover - защита импорта
        raise LLMError(
            "langchain-gigachat не установлен — `pip install langchain-gigachat`"
        ) from exc
    return getattr(langchain_gigachat, name)


def _classify(exc: Exception) -> LLMError:
    """Отображение ошибок SDK/HTTP на типы из llm.base."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401 or "authentication" in name or "unauthorized" in text or "401" in text:
        return AuthError(_with_cause(exc))
    if status == 429 or "ratelimit" in name or "rate limit" in text or "429" in text:
        return RateLimitError(_with_cause(exc))
    return RequestError(_with_cause(exc))


def _with_cause(exc: Exception) -> str:
    """Сообщение об ошибке вместе с первопричиной.

    SDK схлопывает сетевые сбои в общий ConnectError, поэтому по логу не
    отличить обрыв соединения от отказа TLS или таймаута. Настоящая причина
    лежит в __cause__ — разворачиваем цепочку.
    """
    parts = [str(exc) or type(exc).__name__]
    cause = exc.__cause__ or exc.__context__
    depth = 0
    while cause is not None and depth < 3:
        parts.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
        depth += 1
    return " <- ".join(p for p in parts if p.strip())
