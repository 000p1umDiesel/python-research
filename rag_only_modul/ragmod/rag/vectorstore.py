"""Векторное хранилище на ChromaDB (persistent, локальный каталог).

Обёртка намеренно тонкая: наружу торчат только upsert / query / count /
delete_doc / reset, чтобы остальной код ничего не знал про chromadb.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import List, Optional

from .models import DocChunk, Hit

logger = logging.getLogger("rag.vectorstore")

COLLECTION_NAME = "docs"


class VectorStoreError(Exception):
    """Ошибка векторного хранилища."""


class ChromaStore:
    """Персистентная коллекция чанков в ChromaDB.

    Доступ защищён RLock: ретрив вызывается из основного потока, но пайплайн
    активно работает пулами потоков — держим тот же контракт, что и
    store/worldmodel_sqlite.py.
    """

    def __init__(self, path: Path) -> None:
        try:
            import chromadb  # ленивый импорт: без chromadb RAG просто выключается
            from chromadb.config import Settings
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb не установлен — выполните `pip install chromadb`"
            ) from exc

        path.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def path(self) -> Path:
        return self._path

    def count(self) -> int:
        with self._lock:
            return self._collection.count()

    def upsert(self, chunks: List[DocChunk], vectors: List[List[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"чанков {len(chunks)}, векторов {len(vectors)} — количество не совпадает"
            )
        ids = [c.chunk_id() for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "source_path": c.source_path,
                "page": c.page,
                "heading": c.heading,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        with self._lock:
            self._collection.upsert(
                ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas
            )

    def query(self, vector: List[float], k: int) -> List[Hit]:
        with self._lock:
            if self._collection.count() == 0:
                return []
            res = self._collection.query(
                query_embeddings=[vector],
                n_results=max(1, k),
                include=["documents", "metadatas", "distances"],
            )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: List[Hit] = []
        for i, chunk_id in enumerate(ids):
            meta = metas[i] or {}
            # chromadb с hnsw:space=cosine возвращает косинусную дистанцию 1 - sim
            distance = float(dists[i]) if i < len(dists) else 1.0
            hits.append(
                Hit(
                    chunk_id=chunk_id,
                    text=docs[i] if i < len(docs) else "",
                    score=max(0.0, min(1.0, 1.0 - distance)),
                    doc_id=str(meta.get("doc_id", "")),
                    source_path=str(meta.get("source_path", "")),
                    page=int(meta.get("page", 0) or 0),
                    heading=str(meta.get("heading", "")),
                    chunk_index=int(meta.get("chunk_index", 0) or 0),
                )
            )
        return hits

    def list_chunks(self, doc_id: str = "", limit: int = 0,
                    offset: int = 0) -> List[Hit]:
        """Чанки коллекции без векторного поиска — для просмотра корпуса.

        Порядок chromadb не гарантирует, поэтому сортируем по (документ, номер).
        """
        where = {"doc_id": doc_id} if doc_id else None
        kwargs = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        if limit:
            kwargs["limit"] = limit
        if offset:
            kwargs["offset"] = offset
        with self._lock:
            res = self._collection.get(**kwargs)
        hits = [
            _hit(chunk_id, (res.get("documents") or [])[i],
                 (res.get("metadatas") or [])[i])
            for i, chunk_id in enumerate(res.get("ids") or [])
        ]
        hits.sort(key=lambda h: (h.source_path or h.doc_id, h.chunk_index))
        return hits

    def get_chunk(self, chunk_id: str) -> Optional[Hit]:
        """Один чанк по его id (`<файл>#c<N>`)."""
        with self._lock:
            res = self._collection.get(ids=[chunk_id],
                                       include=["documents", "metadatas"])
        ids = res.get("ids") or []
        if not ids:
            return None
        return _hit(ids[0], (res.get("documents") or [""])[0],
                    (res.get("metadatas") or [{}])[0])

    def documents(self) -> List[str]:
        """Список документов, реально лежащих в коллекции."""
        with self._lock:
            res = self._collection.get(include=["metadatas"])
        seen = []
        for meta in res.get("metadatas") or []:
            doc = str((meta or {}).get("doc_id", ""))
            if doc and doc not in seen:
                seen.append(doc)
        return sorted(seen)

    def delete_doc(self, doc_id: str) -> None:
        """Удалить все чанки одного документа (перед его переиндексацией)."""
        with self._lock:
            self._collection.delete(where={"doc_id": doc_id})

    def reset(self) -> None:
        """Снести коллекцию целиком (используется при --reindex)."""
        with self._lock:
            self._client.delete_collection(COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
            )

    def dimension(self) -> Optional[int]:
        """Размерность хранимых векторов (None, если коллекция пуста)."""
        with self._lock:
            if self._collection.count() == 0:
                return None
            res = self._collection.get(limit=1, include=["embeddings"])
        embeddings = res.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        return len(embeddings[0])


def _hit(chunk_id: str, text: str, meta) -> Hit:
    meta = meta or {}
    return Hit(
        chunk_id=chunk_id,
        text=text or "",
        score=0.0,
        doc_id=str(meta.get("doc_id", "")),
        source_path=str(meta.get("source_path", "")),
        page=int(meta.get("page", 0) or 0),
        heading=str(meta.get("heading", "")),
        chunk_index=int(meta.get("chunk_index", 0) or 0),
    )
