"""Разбор PDF через pypdf и нарезка чанков langchain-сплиттером.

Замена docling из основного проекта: тот тянет torch и скачивает layout/table
модели с HuggingFace, что во внутреннем контуре недоступно. Здесь только чистый
Python — постраничный текст из ``pypdf`` и ``RecursiveCharacterTextSplitter``.

Контракт ``chunk_files`` совпадает с docling-версией, поэтому ``rag/indexer.py``
переносится дословно.

Цена замены: у чанка нет ``heading`` (у pypdf нет структуры документа), поэтому
``DocChunk.title()`` деградирует до «файл.pdf, с. 7». Номер страницы при этом
сохраняется — текст режется в пределах страницы.

Оба пакета импортируются лениво: они нужны только на индексации, REPL с ретривом
обходится без них.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from .models import DocChunk

logger = logging.getLogger("rag.chunking")

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200

# Порядок важен: сначала пробуем резать по абзацам, в самом конце — по символам.
_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]

# Страница короче — это колонтитул или пустая страница скана, чанк из неё
# только зашумит поиск.
_MIN_PAGE_CHARS = 40


class ChunkingError(Exception):
    """Ошибка разбора документа."""


class PdfChunker:
    """Конвертер PDF -> чанки. Один экземпляр переиспользуется на весь батч."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise ChunkingError(
                "langchain-text-splitters не установлен — выполните "
                "`pip install 'ragmod[ingest]'` или `pip install langchain-text-splitters`"
            ) from exc
        try:
            import pypdf  # noqa: F401
        except ImportError as exc:
            raise ChunkingError(
                "pypdf не установлен — выполните `pip install 'ragmod[ingest]'` "
                "или `pip install pypdf`"
            ) from exc

        if chunk_overlap >= chunk_size:
            raise ChunkingError(
                f"RAG_CHUNK_OVERLAP ({chunk_overlap}) должен быть меньше "
                f"RAG_CHUNK_SIZE ({chunk_size})"
            )

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=_SEPARATORS,
            keep_separator=True,
        )

    def chunk_files(
        self, paths: List[Path], docs_dir: Path
    ) -> Iterator[Tuple[Path, List[DocChunk], Optional[str]]]:
        """Пройти по файлам батчем.

        Отдаёт (путь, чанки, ошибка). Один битый PDF не должен ронять весь
        прогон, поэтому ошибка возвращается строкой — как у docling с
        ``raises_on_error=False``.
        """
        for path in paths:
            try:
                chunks = self._to_chunks(path, docs_dir)
            except Exception as exc:  # noqa: BLE001 - см. докстринг
                logger.warning("не удалось разобрать %s: %s", path, exc)
                yield path, [], str(exc)
                continue
            yield path, chunks, None

    def _to_chunks(self, path: Path, docs_dir: Path) -> List[DocChunk]:
        from pypdf import PdfReader

        rel = _relative(path, docs_dir)
        reader = PdfReader(str(path))

        chunks: List[DocChunk] = []
        index = 0
        # Режем постранично, а не по всему документу сразу: так у чанка остаётся
        # честный номер страницы, а не «страница первого попавшегося куска».
        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - битая страница не фатальна
                logger.warning("%s, с. %d: текст не извлечён (%s)", rel, page_no, exc)
                continue

            text = _clean(text)
            if len(text) < _MIN_PAGE_CHARS:
                continue

            for piece in self._splitter.split_text(text):
                piece = piece.strip()
                if not piece:
                    continue
                chunks.append(
                    DocChunk(
                        doc_id=rel,
                        chunk_index=index,
                        text=piece,
                        source_path=rel,
                        page=page_no,
                        heading="",
                    )
                )
                index += 1
        return chunks


def _clean(text: str) -> str:
    """Убрать переносы строк внутри абзацев — pypdf рвёт строки по вёрстке."""
    lines = [line.rstrip() for line in text.splitlines()]
    out: List[str] = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        # Перенос по дефису: «стои-\nмость» -> «стоимость».
        if out and out[-1].endswith("-"):
            out[-1] = out[-1][:-1] + line.lstrip()
            continue
        if out and out[-1]:
            out[-1] = f"{out[-1]} {line.lstrip()}"
            continue
        out.append(line.lstrip())
    return "\n".join(out).strip()


def _relative(path: Path, docs_dir: Path) -> str:
    try:
        return str(path.relative_to(docs_dir))
    except ValueError:
        return path.name


def find_pdfs(docs_dir: Path) -> List[Path]:
    if not docs_dir.exists():
        return []
    return sorted(docs_dir.rglob("*.pdf"))
