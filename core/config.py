"""Environment-driven configuration — slim port of internal/config/config.go.

Only what the CLI needs: LLM (OpenAI-compatible), search (Tavily), strategy defaults,
cache TTL, timeouts, local data paths, and the full set of AGENT_*/pipeline feature
flags (ported 1:1 with identical names and defaults).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def env_bool(key: str, default: bool = False) -> bool:
    """Port of service.serviceEnvBool: 1/true/yes are truthy."""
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


@dataclass
class Config:
    # LLM
    llm_provider: str = "mock"          # "openai" | "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.3
    # Таймаут одного HTTP-запроса к чат-эндпоинту и число ретраев SDK.
    # Ретраятся 408/409/429/5xx и обрывы соединения; пауза считается самим SDK
    # как min(0.5*2^n, 8) секунд с джиттером, поэтому 6 ретраев — это ~20 с ожидания.
    openai_timeout_sec: float = 300.0
    openai_max_retries: int = 2

    # Embeddings (RAG) — намеренно отдельный провайдер: чат и эмбеддинги часто
    # живут по разным адресам, наследование OPENAI_* давало бы чужой ключ.
    embedding_provider: str = "openai"  # "openai" | "mock"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 64
    embedding_timeout_sec: float = 120.0
    embedding_max_retries: int = 2

    # RAG: пороги ретрива и судьи
    rag_top_k: int = 8                  # сколько чанков поднимать из векторной БД
    rag_min_score: float = 0.30         # отсечка по косинусной близости
    rag_min_hits: int = 2               # меньше — сразу в веб, судью не зовём
    rag_judge_min_confidence: float = 0.6
    rag_max_tokens_per_chunk: int = 512
    # сколько пробелов судьи уходит в веб (0 — без лимита, как было: max_queries стратегии).
    # каждый пробел стоит полного сегментного поиска, поэтому лимит здесь — главный
    # рычаг расхода Tavily-кредитов
    rag_max_gaps: int = 2

    # Search
    search_provider: str = "tavily"     # "tavily" | "mock"
    tavily_api_key: str = ""

    # Pipeline defaults
    default_strategy: str = "standard"
    cache_ttl_sec: int = 3600
    source_timeout_sec: int = 15
    log_level: str = "info"

    # Local storage
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "worldmodel.db"

    @property
    def sources_path(self) -> Path:
        return self.data_dir / "sources.json"

    @property
    def docs_dir(self) -> Path:
        """Каталог с исходными PDF (индексируется в векторную БД)."""
        return self.data_dir.parent / "docs"

    @property
    def vectordb_path(self) -> Path:
        return self.data_dir / "vectordb"

    @property
    def rag_manifest_path(self) -> Path:
        return self.data_dir / "rag_manifest.json"


def load() -> Config:
    """Load config from environment (after .env has been read by the caller)."""
    cfg = Config(
        llm_provider=_env("LLM_PROVIDER", "mock"),
        openai_api_key=_env("OPENAI_API_KEY"),
        openai_base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        openai_timeout_sec=_env_float("OPENAI_TIMEOUT_SEC", 300.0),
        openai_max_retries=_env_int("OPENAI_MAX_RETRIES", 2),
        embedding_provider=_env("EMBEDDING_PROVIDER", "openai"),
        embedding_api_key=_env("EMBEDDING_API_KEY"),
        embedding_base_url=_env("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
        embedding_model=_env("EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 64),
        embedding_timeout_sec=_env_float("EMBEDDING_TIMEOUT_SEC", 120.0),
        embedding_max_retries=_env_int("EMBEDDING_MAX_RETRIES", 2),
        rag_top_k=_env_int("RAG_TOP_K", 8),
        rag_min_score=_env_float("RAG_MIN_SCORE", 0.30),
        rag_min_hits=_env_int("RAG_MIN_HITS", 2),
        rag_judge_min_confidence=_env_float("RAG_JUDGE_MIN_CONFIDENCE", 0.6),
        rag_max_tokens_per_chunk=_env_int("RAG_MAX_TOKENS_PER_CHUNK", 512),
        rag_max_gaps=_env_int("RAG_MAX_GAPS", 2),
        search_provider=_env("SEARCH_PROVIDER", "tavily"),
        tavily_api_key=_env("TAVILY_API_KEY"),
        default_strategy=_env("DEFAULT_STRATEGY", "standard"),
        cache_ttl_sec=_env_int("CACHE_TTL_SEC", 3600),
        source_timeout_sec=_env_int("SOURCE_TIMEOUT_SEC", 15),
        log_level=_env("LOG_LEVEL", "info"),
    )
    try:
        cfg.openai_temperature = float(_env("OPENAI_TEMPERATURE", "0.3"))
    except ValueError:
        cfg.openai_temperature = 0.3

    # If keys are absent, silently fall back to mock providers so the app still runs.
    if cfg.llm_provider == "openai" and not cfg.openai_api_key:
        cfg.llm_provider = "mock"
    if cfg.search_provider == "tavily" and not cfg.tavily_api_key:
        cfg.search_provider = "mock"
    if cfg.embedding_provider == "openai" and not cfg.embedding_api_key:
        cfg.embedding_provider = "mock"

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def load_dotenv_if_present() -> None:
    """Load a .env file next to the project root if python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    # look for python/.env then repo-root/.env
    here = Path(__file__).resolve().parent.parent
    for candidate in (here / ".env", here.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate)
            return
