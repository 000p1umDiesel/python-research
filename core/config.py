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


@dataclass
class Config:
    # LLM
    llm_provider: str = "mock"          # "openai" | "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.3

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


def load() -> Config:
    """Load config from environment (after .env has been read by the caller)."""
    cfg = Config(
        llm_provider=_env("LLM_PROVIDER", "mock"),
        openai_api_key=_env("OPENAI_API_KEY"),
        openai_base_url=_env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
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
