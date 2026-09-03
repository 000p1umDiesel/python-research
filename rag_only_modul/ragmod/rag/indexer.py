"""Индексация docs/ в векторную БД.

Держит манифест (data/rag_manifest.json) с sha256 каждого файла, поэтому
повторный прогон переиндексирует только изменившиеся документы.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .chunking import PdfChunker, find_pdfs
from .models import DocChunk, IndexStats

logger = logging.getLogger("rag.indexer")

Progress = Callable[[str], None]


def _noop(_: str) -> None:
    return None


class Indexer:
    def __init__(self, store, embedder, manifest_path: Path,
                 chunk_size: int = 1200, chunk_overlap: int = 200) -> None:
        self._store = store
        self._embedder = embedder
        self._manifest_path = manifest_path
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------ #

    def index(self, docs_dir: Path, reindex: bool = False, dry_run: bool = False,
              progress: Optional[Progress] = None) -> IndexStats:
        say = progress or _noop
        stats = IndexStats()

        paths = find_pdfs(docs_dir)
        stats.files_total = len(paths)
        if not paths:
            say(f"в {docs_dir} не найдено ни одного PDF")
            return stats

        manifest = {} if reindex else self.load_manifest()
        if reindex and not dry_run:
            say("--reindex: очищаю коллекцию")
            self._store.reset()

        todo: List[Path] = []
        for path in paths:
            rel = _relative(path, docs_dir)
            digest = _sha256(path)
            entry = manifest.get(rel)
            if entry and entry.get("sha256") == digest and entry.get("model") == self._embedder.model:
                stats.files_skipped += 1
                logger.info("пропуск (не изменился): %s", rel)
                continue
            todo.append(path)

        say(f"файлов: {stats.files_total}, к индексации: {len(todo)}, "
            f"без изменений: {stats.files_skipped}")
        if dry_run:
            for path in todo:
                say(f"  [dry-run] {_relative(path, docs_dir)}")
            return stats
        if not todo:
            return stats

        chunker = PdfChunker(chunk_size=self._chunk_size, chunk_overlap=self._chunk_overlap)
        for i, (path, chunks, error) in enumerate(chunker.chunk_files(todo, docs_dir), start=1):
            rel = _relative(path, docs_dir)
            prefix = f"файл {i}/{len(todo)}: {rel}"
            if error:
                stats.files_failed += 1
                stats.errors.append(f"{rel}: {error}")
                logger.warning("разбор не удался %s: %s", rel, error)
                say(f"{prefix} — ОШИБКА: {error}")
                continue
            if not chunks:
                stats.files_failed += 1
                stats.errors.append(f"{rel}: текст не извлечён (скан без OCR?)")
                say(f"{prefix} — пусто, текст не извлечён")
                continue

            try:
                self._store.delete_doc(rel)
                self._embed_and_store(chunks)
            except Exception as exc:  # noqa: BLE001
                stats.files_failed += 1
                stats.errors.append(f"{rel}: {exc}")
                logger.warning("индексация не удалась %s: %s", rel, exc)
                say(f"{prefix} — ОШИБКА индексации: {exc}")
                continue

            stats.files_indexed += 1
            stats.chunks_indexed += len(chunks)
            manifest[rel] = {
                "sha256": _sha256(path),
                "chunks": len(chunks),
                "model": self._embedder.model,
                "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self.save_manifest(manifest)
            say(f"{prefix} → {len(chunks)} чанков")

        stats.embed_requests = getattr(self._embedder, "requests", 0)
        return stats

    # ------------------------------------------------------------------ #

    def _embed_and_store(self, chunks: List[DocChunk]) -> None:
        vectors = self._embedder.embed([c.text for c in chunks])
        self._store.upsert(chunks, vectors)

    def load_manifest(self) -> Dict[str, dict]:
        if not self._manifest_path.exists():
            return {}
        try:
            with self._manifest_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("манифест повреждён (%s), считаем пустым", exc)
            return {}
        return data.get("documents", {})

    def save_manifest(self, manifest: Dict[str, dict]) -> None:
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": self._embedder.model, "documents": manifest}
        with self._manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _relative(path: Path, docs_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(docs_dir.resolve()))
    except ValueError:
        return path.name
