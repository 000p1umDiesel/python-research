"""Доменные типы RAG-слоя: чанк документа и статистика индексации.

Никаких внешних зависимостей — по образцу core/models.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


def _slug(path: str) -> str:
    """Стабильный идентификатор документа из относительного пути."""
    return path.replace("\\", "/").strip("/")


@dataclass
class DocChunk:
    """Один фрагмент документа, готовый к эмбеддингу и записи в векторную БД."""

    doc_id: str          # относительный путь к файлу внутри docs/ (стабильный ключ)
    chunk_index: int     # порядковый номер чанка внутри документа
    text: str
    source_path: str     # относительный путь (для отображения)
    page: int = 0        # номер страницы PDF (0 — неизвестно)
    heading: str = ""    # заголовок раздела (пусто: у pypdf нет структуры документа)
    token_count: int = 0

    def chunk_id(self) -> str:
        """Уникальный id внутри коллекции ChromaDB."""
        return f"{_slug(self.doc_id)}#c{self.chunk_index}"

    def uri(self) -> str:
        """Псевдо-URL чанка.

        По нему пайплайн дедуплицирует источники (``_search_with_cache`` и
        ``_merge_search_results`` сравнивают именно url), поэтому он обязан быть
        уникальным и стабильным между запусками.
        """
        return f"doc://{self.chunk_id()}"

    def title(self) -> str:
        """Человекочитаемый заголовок: «отчёт.pdf, с. 12 — Структура затрат»."""
        parts = [self.source_path]
        if self.page:
            parts.append(f"с. {self.page}")
        title = ", ".join(parts)
        if self.heading:
            title = f"{title} — {self.heading}"
        return title


@dataclass
class IndexStats:
    """Итог прогона индексации."""

    files_total: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks_indexed: int = 0
    embed_requests: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class Hit:
    """Результат поиска по векторной БД."""

    chunk_id: str
    text: str
    score: float          # косинусная близость, шкала [0, 1]
    doc_id: str = ""
    source_path: str = ""
    page: int = 0
    heading: str = ""
    chunk_index: int = 0
