"""Клиент эмбеддингов поверх GigaChat.

Работает через тот же ``GigaClient``, что и чат: один OAuth-токен на процесс.
Наружу торчит утиный контракт, который ждут ``Indexer`` и ``DocRetriever``:
``.model``, ``.requests``, ``.embed(texts)``, ``.embed_one(text)``.

``MockEmbedder`` перенесён из основного проекта дословно — им прогоняется весь
конвейер без кредов.
"""

from __future__ import annotations

import hashlib
import logging
import math
import struct
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from ..llm.gigachat import GigaClient

logger = logging.getLogger("rag.embeddings")

MOCK_DIM = 256


class EmbeddingError(Exception):
    """Базовая ошибка слоя эмбеддингов."""


class EmbeddingAuthError(EmbeddingError):
    """Неверный или отсутствующий ключ."""


class GigaChatEmbedder:
    """Эмбеддинги через ``langchain_gigachat.GigaChatEmbeddings``."""

    def __init__(self, giga: "GigaClient", batch_size: int = 32) -> None:
        self._giga = giga
        self._batch_size = max(1, batch_size)
        self.requests = 0

    @property
    def model(self) -> str:
        # Префикс провайдера попадает в манифест: смена модели или провайдера
        # автоматически заставит переиндексацию (см. rag/indexer.py).
        return f"gigachat/{self._giga.embeddings_model}"

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_one(self, text: str) -> List[float]:
        try:
            self.requests += 1
            return list(self._giga.embeddings().embed_query(text))
        except Exception as exc:  # noqa: BLE001 - нормализуем ошибки SDK
            raise _classify(exc) from exc

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        try:
            self.requests += 1
            vectors = self._giga.embeddings().embed_documents(batch)
        except Exception as exc:  # noqa: BLE001 - нормализуем ошибки SDK
            raise _classify(exc) from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"провайдер вернул {len(vectors)} векторов на {len(batch)} текстов"
            )
        return [list(v) for v in vectors]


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
    """Нормализация ошибок SDK (по образцу llm/gigachat.py)."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "authentication" in name or "401" in msg or "unauthorized" in msg:
        return EmbeddingAuthError(f"ошибка авторизации эмбеддингов: {exc}")
    return EmbeddingError(f"запрос эмбеддингов не удался: {exc}")
