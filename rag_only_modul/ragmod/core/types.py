"""Единый тип «найденный фрагмент», на котором говорит весь конвейер.

В основном проекте эту роль играл ``search.base.SearchResult`` — общий тип для
веб-результатов и чанков из векторной БД. Здесь веба нет, поэтому тип живёт в
домене под своим именем, но поля оставлены прежними: агенты, судья, критик и
``_to_source_refs`` работают с ним без единой правки, а нумерация ``[S#]``
остаётся позиционной по одному списку.
"""

from __future__ import annotations

from dataclasses import dataclass

SEGMENT_DOCS = "docs"


@dataclass
class DocResult:
    title: str
    url: str  # doc://<относительный путь>#c<номер чанка>
    content: str
    score: float = 0.0  # косинусная близость, шкала [0, 1]
    segment: str = SEGMENT_DOCS
