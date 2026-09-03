"""Сборка RAG-компонентов из конфига.

Живёт отдельно от CLI, потому что тем же кодом пользуются и `python -m ingest`,
и команды `/ingest` / `/docs` в REPL.
"""

from __future__ import annotations

import logging
from typing import Optional

from core import config as config_mod

logger = logging.getLogger("ingest.factory")


def build_embedder(cfg: config_mod.Config):
    """Клиент эмбеддингов: свой провайдер, не связанный с LLM."""
    from rag.embeddings import EmbeddingError, MockEmbedder, OpenAIEmbedder

    if cfg.embedding_provider == "openai":
        try:
            return OpenAIEmbedder(
                api_key=cfg.embedding_api_key,
                base_url=cfg.embedding_base_url,
                model=cfg.embedding_model,
                batch_size=cfg.embedding_batch_size,
                timeout=cfg.embedding_timeout_sec,
                max_retries=cfg.embedding_max_retries,
            )
        except EmbeddingError as exc:
            logger.warning("эмбеддинги недоступны (%s), переключаюсь на mock", exc)
    return MockEmbedder()


def build_store(cfg: config_mod.Config):
    """Векторное хранилище; None, если chromadb не установлен."""
    try:
        from rag.vectorstore import ChromaStore, VectorStoreError
    except ImportError as exc:  # pragma: no cover
        logger.warning("векторное хранилище недоступно: %s", exc)
        return None
    try:
        return ChromaStore(cfg.vectordb_path)
    except VectorStoreError as exc:
        logger.warning("векторное хранилище недоступно: %s", exc)
        return None


def build_retriever(cfg: config_mod.Config) -> Optional[object]:
    """DocRetriever или None, если RAG собрать не удалось."""
    store = build_store(cfg)
    if store is None:
        return None
    from rag.retriever import DocRetriever

    return DocRetriever(
        store=store,
        embedder=build_embedder(cfg),
        top_k=cfg.rag_top_k,
        min_score=cfg.rag_min_score,
    )


def build_indexer(cfg: config_mod.Config, store=None, embedder=None):
    """Indexer или None, если векторное хранилище недоступно."""
    store = store if store is not None else build_store(cfg)
    if store is None:
        return None
    from rag.indexer import Indexer

    return Indexer(
        store=store,
        embedder=embedder if embedder is not None else build_embedder(cfg),
        manifest_path=cfg.rag_manifest_path,
        max_tokens=cfg.rag_max_tokens_per_chunk,
    )
