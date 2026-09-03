"""Ретрив по локальной векторной БД: запрос -> список SearchResult.

Отдаём именно search.base.SearchResult, потому что весь конвейер ниже (агенты,
критик, блок сегментов, _to_source_refs) говорит на этом типе, — так локальные
документы попадают в те же промпты и ту же нумерацию [S#], что и веб-источники.
"""

from __future__ import annotations

import logging
from typing import List

from search.base import SearchResult

logger = logging.getLogger("rag.retriever")

SEGMENT_DOCS = "docs"
MAX_CHUNK_CHARS = 2000


class DocRetriever:
    def __init__(self, store, embedder, top_k: int = 8, min_score: float = 0.3) -> None:
        self._store = store
        self._embedder = embedder
        self._top_k = max(1, top_k)
        self._min_score = min_score
        self._dim_checked = False

    # ------------------------------------------------------------------ #

    def count(self) -> int:
        try:
            return self._store.count()
        except Exception as exc:  # noqa: BLE001
            logger.warning("не удалось получить размер коллекции: %s", exc)
            return 0

    def is_empty(self) -> bool:
        return self.count() == 0

    @property
    def min_score(self) -> float:
        return self._min_score

    @property
    def top_k(self) -> int:
        return self._top_k

    def retrieve(self, query: str) -> List[SearchResult]:
        """Найти релевантные чанки. Любая ошибка -> пустой список (RAG молча
        выключается, пайплайн уходит в веб)."""
        try:
            vector = self._embedder.embed_one(query)
        except Exception as exc:  # noqa: BLE001
            logger.warning("эмбеддинг запроса не удался: %s", exc)
            return []

        if not self._check_dimension(len(vector)):
            return []

        try:
            hits = self._store.query(vector, self._top_k)
        except Exception as exc:  # noqa: BLE001
            logger.warning("поиск по векторной БД не удался: %s", exc)
            return []

        kept = [h for h in hits if h.score >= self._min_score]
        if hits:
            logger.info(
                "ретрив: поднято %d, после отсечки %.2f — %d (скоры %.2f…%.2f)",
                len(hits), self._min_score, len(kept), hits[0].score, hits[-1].score,
            )
        else:
            logger.info("ретрив: попаданий нет")

        results: List[SearchResult] = []
        for hit in kept:
            content = hit.text
            if len(content) > MAX_CHUNK_CHARS:
                content = content[:MAX_CHUNK_CHARS] + "..."
            results.append(
                SearchResult(
                    title=_title(hit),
                    url=f"doc://{hit.chunk_id}",
                    content=content,
                    score=hit.score,
                    segment=SEGMENT_DOCS,
                )
            )
        return results

    # ------------------------------------------------------------------ #

    def _check_dimension(self, dim: int) -> bool:
        """Смена EMBEDDING_MODEL без --reindex даёт векторы другой размерности.
        Лучше громко выключить RAG, чем молча искать по несовместимой базе."""
        if self._dim_checked:
            return True
        try:
            stored = self._store.dimension()
        except Exception:  # noqa: BLE001
            stored = None
        if stored is not None and stored != dim:
            logger.error(
                "размерность эмбеддингов не совпадает: в базе %d, у модели %s — %d. "
                "RAG отключён, выполните `python -m ingest --reindex`",
                stored, getattr(self._embedder, "model", "?"), dim,
            )
            return False
        self._dim_checked = True
        return True


def _title(hit) -> str:
    parts = [hit.source_path or hit.doc_id or hit.chunk_id]
    if hit.page:
        parts.append(f"с. {hit.page}")
    title = ", ".join(parts)
    if hit.heading:
        title = f"{title} — {hit.heading}"
    return title
