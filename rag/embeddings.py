"""Клиент эмбеддингов: любой OpenAI-совместимый эндпоинт.

Полностью независим от LLM-клиента (llm/openai_client.py): свои base_url, ключ и
модель, потому что чат и эмбеддинги часто живут у разных провайдеров и тихая
подстановка чужого ключа — источник трудноуловимых ошибок.

Стиль повторяет llm/openai_client.py: ленивый импорт SDK внутри __init__ и
нормализация ошибок провайдера в свои типы.
"""

from __future__ import annotations

import hashlib
import logging
import math
import struct
from typing import List

logger = logging.getLogger("rag.embeddings")

MOCK_DIM = 256


class EmbeddingError(Exception):
    """Базовая ошибка слоя эмбеддингов."""


class EmbeddingAuthError(EmbeddingError):
    """Неверный или отсутствующий ключ."""


class OpenAIEmbedder:
    """Эмбеддинги через OpenAI-совместимый /v1/embeddings."""

    def __init__(self, api_key: str, base_url: str, model: str,
                 batch_size: int = 64, timeout: float = 120.0,
                 max_retries: int = 2) -> None:
        try:
            from openai import OpenAI  # ленивый импорт: mock-путь работает без SDK
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError(
                "openai SDK не установлен — выполните `pip install openai`"
            ) from exc

        if not api_key:
            raise EmbeddingAuthError("EMBEDDING_API_KEY пуст")

        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )
        self._model = model
        self._batch_size = max(1, batch_size)
        self.requests = 0  # счётчик обращений к API (для сводки индексации)

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Посчитать эмбеддинги пачками по batch_size."""
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start:start + self._batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        try:
            resp = self._client.embeddings.create(model=self._model, input=batch)
        except Exception as exc:  # noqa: BLE001
            raise _classify(exc) from exc
        self.requests += 1
        # порядок в ответе не гарантирован спецификацией — сортируем по index
        items = sorted(resp.data, key=lambda d: d.index)
        return [list(item.embedding) for item in items]


class MockEmbedder:
    """Детерминированный офлайн-эмбеддер (hash -> вектор).

    Нужен ровно для того же, что MockLLMClient: прогнать весь конвейер без ключей.
    Семантики не даёт, но одинаковый текст всегда даёт одинаковый вектор, а
    пересекающиеся тексты — коррелированные, чего хватает для smoke-прогона.
    """

    def __init__(self, dim: int = MOCK_DIM) -> None:
        self._dim = dim
        self.requests = 0

    @property
    def model(self) -> str:
        return "mock"

    def embed(self, texts: List[str]) -> List[List[float]]:
        self.requests += 1
        return [self._vector(t) for t in texts]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]

    def _vector(self, text: str) -> List[float]:
        # мешок слов -> детерминированные позиции, чтобы похожие тексты были ближе
        vec = [0.0] * self._dim
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            idx = struct.unpack("<I", digest[:4])[0] % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


def _classify(exc: Exception) -> EmbeddingError:
    """Нормализация ошибок SDK (по образцу llm/openai_client.py:71)."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "authentication" in name or "401" in msg or "unauthorized" in msg:
        return EmbeddingAuthError(f"ошибка авторизации эмбеддингов: {exc}")
    return EmbeddingError(f"запрос эмбеддингов не удался: {exc}")
