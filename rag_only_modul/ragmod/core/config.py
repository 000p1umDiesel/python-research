"""Конфигурация из окружения — версия основного core/config.py без веба.

Что осталось: GigaChat (чат + эмбеддинги через один OAuth), пороги RAG, размер
чанка, стратегия по умолчанию, пути к локальным данным и полный набор
AGENT_*-флагов (перенесены 1:1, те же имена и значения по умолчанию).

Что убрано: SEARCH_PROVIDER / TAVILY_API_KEY, CACHE_TTL_SEC, SOURCE_TIMEOUT_SEC,
SEGMENTS_ENABLED, SEARCH_DOMAIN_FILTER_DISABLED, QUERY_EXPANSION_DISABLED,
RAG_DISABLED и RAG_WEB_FALLBACK_DISABLED — в этом модуле выключать нечего.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def env_bool(key: str, default: bool = False) -> bool:
    """Порт service.serviceEnvBool: истинны 1/true/yes."""
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes")


def _env(key: str, default: str = "") -> str:
    value = os.getenv(key)
    return value if value not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Корень модуля: .../rag_only_modul (на уровень выше пакета ragmod).
_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    # --- LLM ---
    llm_provider: str = "mock"  # "gigachat" | "mock"

    # --- GigaChat: один клиент обслуживает и чат, и эмбеддинги ---
    gigachat_base_url: str = ""
    gigachat_oauth_url: str = ""
    gigachat_username: str = ""
    gigachat_password: str = ""
    gigachat_client_id: str = "Free-for-charge"
    gigachat_scope: str = "openid"
    gigachat_grant_type: str = "password"
    gigachat_chat_model: str = "GigaChat-3-Ultra"
    gigachat_embeddings_model: str = "EmbeddingsGigaR"
    gigachat_temperature: float = 0.1
    gigachat_timeout_sec: float = 180.0
    # Внутренний контур обычно закрыт самоподписанным сертификатом.
    gigachat_verify_ssl: bool = False

    # --- Эмбеддинги ---
    # Провайдер отделён от чата намеренно: mock-эмбеддер позволяет прогнать весь
    # конвейер без кредов (поиск будет неосмысленным, но код отработает целиком).
    embedding_provider: str = "mock"  # "gigachat" | "mock"
    embedding_batch_size: int = 32

    # --- RAG: пороги ретрива и судьи ---
    rag_top_k: int = 8
    rag_min_score: float = 0.30
    rag_min_hits: int = 2
    rag_judge_min_confidence: float = 0.6

    # --- RAG: нарезка чанков (langchain RecursiveCharacterTextSplitter, в символах) ---
    rag_chunk_size: int = 1200
    rag_chunk_overlap: int = 200

    # --- Пайплайн ---
    default_strategy: str = "standard"  # quick | standard | deep
    log_level: str = "info"

    data_dir: Path = field(default_factory=lambda: _ROOT / "data")

    # --- производные пути ---

    @property
    def db_path(self) -> Path:
        """SQLite мировой модели."""
        return self.data_dir / "worldmodel.db"

    @property
    def docs_dir(self) -> Path:
        """Каталог с исходными PDF."""
        return _ROOT / "docs"

    @property
    def vectordb_path(self) -> Path:
        """Каталог ChromaDB."""
        return self.data_dir / "vectordb"

    @property
    def rag_manifest_path(self) -> Path:
        """Манифест проиндексированных файлов (sha256 + число чанков + модель)."""
        return self.data_dir / "rag_manifest.json"


def load() -> Config:
    """Собрать конфиг из окружения (.env читает вызывающая сторона)."""
    cfg = Config(
        llm_provider=_env("LLM_PROVIDER", "mock"),
        gigachat_base_url=_env("GIGACHAT_BASE_URL").strip(),
        gigachat_oauth_url=_env("GIGACHAT_OAUTH_URL").strip(),
        gigachat_username=_env("GIGACHAT_USERNAME"),
        gigachat_password=_env("GIGACHAT_PASSWORD"),
        gigachat_client_id=_env("GIGACHAT_CLIENT_ID", "Free-for-charge"),
        gigachat_scope=_env("GIGACHAT_SCOPE", "openid"),
        gigachat_grant_type=_env("GIGACHAT_GRANT_TYPE", "password"),
        gigachat_chat_model=_env("GIGACHAT_CHAT_MODEL", "GigaChat-3-Ultra"),
        gigachat_embeddings_model=_env("GIGACHAT_EMBEDDINGS_MODEL", "EmbeddingsGigaR"),
        gigachat_temperature=_env_float("GIGACHAT_TEMPERATURE", 0.1),
        gigachat_timeout_sec=_env_float("GIGACHAT_TIMEOUT_SEC", 180.0),
        gigachat_verify_ssl=env_bool("GIGACHAT_VERIFY_SSL", False),
        embedding_provider=_env("EMBEDDING_PROVIDER", "gigachat"),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 32),
        rag_top_k=_env_int("RAG_TOP_K", 8),
        rag_min_score=_env_float("RAG_MIN_SCORE", 0.30),
        rag_min_hits=_env_int("RAG_MIN_HITS", 2),
        rag_judge_min_confidence=_env_float("RAG_JUDGE_MIN_CONFIDENCE", 0.6),
        rag_chunk_size=_env_int("RAG_CHUNK_SIZE", 1200),
        rag_chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 200),
        default_strategy=_env("DEFAULT_STRATEGY", "standard"),
        log_level=_env("LOG_LEVEL", "info"),
    )

    # Нет адресов GigaChat — тихо откатываемся на mock, чтобы модуль стартовал
    # без кредов (как это делает основной проект при пустом OPENAI_API_KEY).
    if not cfg.gigachat_base_url or not cfg.gigachat_oauth_url:
        cfg.llm_provider = "mock"
        cfg.embedding_provider = "mock"

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def load_dotenv_if_present() -> None:
    """Прочитать .env рядом с модулем, если установлен python-dotenv."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidate = _ROOT / ".env"
    if candidate.exists():
        load_dotenv(candidate)
