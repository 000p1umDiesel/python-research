"""Разбор PDF через docling и нарезка на чанки HybridChunker'ом.

docling импортируется лениво: он тянет тяжёлые зависимости и нужен только на
индексации — REPL с ретривом обходится без него.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from .models import DocChunk

logger = logging.getLogger("rag.chunking")

DEFAULT_MAX_TOKENS = 512
DEFAULT_TOKENIZER_MODEL = "cl100k_base"


class ChunkingError(Exception):
    """Ошибка разбора документа."""


class PdfChunker:
    """Конвертер PDF -> чанки. Один экземпляр переиспользуется на весь батч."""

    def __init__(self, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        try:
            from docling.document_converter import DocumentConverter
            from docling.chunking import HybridChunker
        except ImportError as exc:
            raise ChunkingError(
                "docling не установлен — выполните `pip install 'fintech-researcher-cli[ingest]'` "
                "или `pip install docling`"
            ) from exc

        self._converter = DocumentConverter()
        self._chunker = HybridChunker(
            tokenizer=_build_tokenizer(max_tokens), merge_peers=True
        )

    def chunk_files(self, paths: List[Path], docs_dir: Path
                    ) -> Iterator[Tuple[Path, List[DocChunk], Optional[str]]]:
        """Пройти по файлам батчем.

        Отдаёт (путь, чанки, ошибка). ``raises_on_error=False`` — один битый PDF
        не должен ронять весь прогон, ошибка возвращается строкой.
        """
        results = self._converter.convert_all(paths, raises_on_error=False)
        for res in results:
            path = Path(getattr(res.input, "file", "")) if getattr(res, "input", None) else None
            path = path or paths[0]
            status = str(getattr(res, "status", "")).lower()
            if getattr(res, "document", None) is None or "fail" in status:
                errors = getattr(res, "errors", None) or []
                detail = "; ".join(str(e) for e in errors) or status or "неизвестная ошибка"
                yield path, [], detail
                continue
            try:
                chunks = self._to_chunks(res.document, path, docs_dir)
            except Exception as exc:  # noqa: BLE001
                yield path, [], f"нарезка не удалась: {exc}"
                continue
            yield path, chunks, None

    def _to_chunks(self, document, path: Path, docs_dir: Path) -> List[DocChunk]:
        rel = _relative(path, docs_dir)
        out: List[DocChunk] = []
        for i, chunk in enumerate(self._chunker.chunk(dl_doc=document)):
            text = self._chunker.contextualize(chunk=chunk)
            if not text.strip():
                continue
            out.append(
                DocChunk(
                    doc_id=rel,
                    chunk_index=i,
                    text=text,
                    source_path=rel,
                    page=_first_page(chunk),
                    heading=_heading(chunk),
                )
            )
        return out


def _build_tokenizer(max_tokens: int):
    """Токенайзер на tiktoken — он уже стоит и не тянет transformers/torch."""
    try:
        import tiktoken
        from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

        return OpenAITokenizer(
            tokenizer=tiktoken.get_encoding(DEFAULT_TOKENIZER_MODEL),
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("tiktoken-токенайзер недоступен (%s), берём дефолтный docling", exc)
        return None


def _first_page(chunk) -> int:
    """Номер первой страницы чанка из provenance docling."""
    meta = getattr(chunk, "meta", None)
    for item in getattr(meta, "doc_items", None) or []:
        for prov in getattr(item, "prov", None) or []:
            page = getattr(prov, "page_no", 0)
            if page:
                return int(page)
    return 0


def _heading(chunk) -> str:
    meta = getattr(chunk, "meta", None)
    headings = getattr(meta, "headings", None) or []
    return " / ".join(str(h) for h in headings if h)


def _relative(path: Path, docs_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(docs_dir.resolve()))
    except ValueError:
        return path.name


def find_pdfs(docs_dir: Path) -> List[Path]:
    """Все PDF внутри каталога, рекурсивно, в стабильном порядке."""
    if not docs_dir.exists():
        return []
    return sorted(p for p in docs_dir.rglob("*.pdf") if p.is_file())
