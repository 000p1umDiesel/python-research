"""Сборка компонентов из конфига — единственная точка выбора провайдеров.

Ей пользуются и CLI индексации, и REPL, поэтому проводка одна, а не две.

Отличие от основного проекта: билдеры принимают уже готовые ``store``/``embedder``.
Там ``build_retriever`` молча создавал второй ``ChromaStore`` поверх того же
каталога; здесь REPL строит их один раз и переиспользует.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..core import config as config_mod

logger = logging.getLogger("ingest.factory")


def build_giga(cfg: config_mod.Config) -> Optional[object]:
    """Общий GigaChat-клиент (токен на процесс). ``None`` в mock-режиме."""
    if cfg.llm_provider != "gigachat" and cfg.embedding_provider != "gigachat":
        return None
    from ..llm.gigachat import GigaClient

    return GigaClient(
        base_url=cfg.gigachat_base_url,
        oauth_url=cfg.gigachat_oauth_url,
        chat_model=cfg.gigachat_chat_model,
        embeddings_model=cfg.gigachat_embeddings_model,
        temperature=cfg.gigachat_temperature,
        timeout=cfg.gigachat_timeout_sec,
        username=cfg.gigachat_username,
        password=cfg.gigachat_password,
        client_id=cfg.gigachat_client_id,
        scope=cfg.gigachat_scope,
        grant_type=cfg.gigachat_grant_type,
        verify_ssl=cfg.gigachat_verify_ssl,
    )


def build_llm(cfg: config_mod.Config, giga: Optional[object] = None):
    """LLM-клиент: GigaChat или промпт-осведомлённый mock."""
    if cfg.llm_provider == "gigachat":
        from ..llm.gigachat import GigaChatLLM

        return GigaChatLLM(giga if giga is not None else build_giga(cfg))
    from ..llm.mock import MockLLMClient

    return MockLLMClient()


def build_embedder(cfg: config_mod.Config, giga: Optional[object] = None):
    """Эмбеддер: GigaChat или детерминированный mock.

    Любая ошибка настройки — откат на mock: индексация и ретрив должны
    отрабатывать целиком даже без кредов.
    """
    from ..rag.embeddings import EmbeddingError, MockEmbedder

    if cfg.embedding_provider == "gigachat":
        try:
            from ..rag.embeddings import GigaChatEmbedder

            return GigaChatEmbedder(
                giga if giga is not None else build_giga(cfg),
                batch_size=cfg.embedding_batch_size,
            )
        except EmbeddingError as exc:
            logger.warning("эмбеддинги GigaChat недоступны (%s) — переходим на mock", exc)
    return MockEmbedder()


def build_store(cfg: config_mod.Config):
    """Векторная БД. ``None``, если chromadb не установлен или каталог не открыть."""
    try:
        from ..rag.vectorstore import ChromaStore, VectorStoreError
    except ImportError as exc:  # pragma: no cover - защита импорта
        logger.warning("векторная БД недоступна: %s", exc)
        return None
    try:
        return ChromaStore(cfg.vectordb_path)
    except VectorStoreError as exc:
        logger.warning("векторная БД недоступна: %s", exc)
        return None


def build_retriever(cfg: config_mod.Config, store=None, embedder=None) -> Optional[object]:
    """Ретрив по локальным документам. ``None``, если собрать не удалось."""
    store = store if store is not None else build_store(cfg)
    if store is None:
        return None
    from ..rag.retriever import DocRetriever

    return DocRetriever(
        store,
        embedder if embedder is not None else build_embedder(cfg),
        top_k=cfg.rag_top_k,
        min_score=cfg.rag_min_score,
    )


def build_indexer(cfg: config_mod.Config, store=None, embedder=None) -> Optional[object]:
    """Инкрементальная индексация docs/. ``None``, если нет векторной БД."""
    store = store if store is not None else build_store(cfg)
    if store is None:
        return None
    from ..rag.indexer import Indexer

    return Indexer(
        store,
        embedder if embedder is not None else build_embedder(cfg),
        manifest_path=cfg.rag_manifest_path,
        chunk_size=cfg.rag_chunk_size,
        chunk_overlap=cfg.rag_chunk_overlap,
    )
