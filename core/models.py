"""Domain models — port of internal/domain/{errors,trust,source,strategy,query,critic,worldmodel}.go.

Pure data + validation, no external dependencies (mirrors the Go domain package).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from urllib.parse import urlparse


# --------------------------------------------------------------------------- #
# Errors (sentinels) — port of domain/errors.go
# --------------------------------------------------------------------------- #

class DomainError(Exception):
    """Base for all domain sentinel errors, matched by identity like Go's errors.Is."""


def _err(msg: str) -> DomainError:
    return DomainError(msg)


ErrInvalidURL = _err("invalid url")
ErrDuplicateSource = _err("source already exists")
ErrSourceNotFound = _err("source not found")
ErrSourceLimitReached = _err("source limit reached")

ErrEmptyQuery = _err("empty query")
ErrQueryTooLong = _err("query too long")
ErrNoSources = _err("no sources available")
ErrAllSourcesFailed = _err("all sources failed")
ErrLLMFailed = _err("llm request failed")
ErrNoResults = _err("no results found")

ErrInvalidMaxRetries = _err("max retries must be non-negative")
ErrMaxRetriesExceeded = _err("max retries cannot exceed 10")

ErrEmptyContent = _err("empty content")
ErrEmptyEntityName = _err("empty entity name")
ErrInvalidEntityType = _err("invalid entity type")
ErrEmptyQuestion = _err("empty question")

ErrInvalidStrategyType = _err("invalid strategy type")
ErrInvalidMaxQueries = _err("max queries must be between 1 and 10")
ErrInvalidMaxResults = _err("max results must be between 1 and 100")
ErrInvalidAnalysisIter = _err("max analysis iterations must be at least 1")
ErrInvalidTimeoutSeconds = _err("timeout seconds must be at least 1")


# --------------------------------------------------------------------------- #
# Trust — port of domain/trust.go
# --------------------------------------------------------------------------- #

class TrustLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @classmethod
    def is_valid(cls, value: str) -> bool:
        return value in (cls.HIGH.value, cls.MEDIUM.value, cls.LOW.value)

    def __str__(self) -> str:  # noqa: D105
        return self.value


# --------------------------------------------------------------------------- #
# Source — port of domain/source.go
# --------------------------------------------------------------------------- #

MAX_SOURCES_PER_USER = 100


@dataclass
class Source:
    url: str
    name: str = ""
    trust_level: TrustLevel = TrustLevel.MEDIUM
    is_user_added: bool = False
    id: int = 0
    user_id: int = 0
    created_at: Optional[datetime] = None
    segment: str = ""  # сегмент источника: rf / it / consulting (пусто = вне сегментов)

    def validate(self) -> None:
        if not self.url:
            raise ErrInvalidURL
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https"):
            raise ErrInvalidURL
        if not parsed.netloc:
            raise ErrInvalidURL

    def domain(self) -> str:
        if not self.url:
            return ""
        host = urlparse(self.url).netloc
        if host.startswith("www."):
            host = host[4:]
        return host


# --------------------------------------------------------------------------- #
# Strategy — port of domain/strategy.go
# --------------------------------------------------------------------------- #

class StrategyType(str, Enum):
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"

    @classmethod
    def is_valid(cls, value: str) -> bool:
        return value in (cls.QUICK.value, cls.STANDARD.value, cls.DEEP.value)

    def __str__(self) -> str:  # noqa: D105
        return self.value


@dataclass
class Strategy:
    type: StrategyType
    max_queries: int
    max_results: int
    max_analysis_iterations: int
    use_critic: bool
    timeout_seconds: int

    def validate(self) -> None:
        if not StrategyType.is_valid(self.type):
            raise ErrInvalidStrategyType
        if self.max_queries < 1 or self.max_queries > 10:
            raise ErrInvalidMaxQueries
        if self.max_results < 1 or self.max_results > 100:
            raise ErrInvalidMaxResults
        if self.max_analysis_iterations < 1:
            raise ErrInvalidAnalysisIter
        if self.timeout_seconds < 1:
            raise ErrInvalidTimeoutSeconds


def quick_strategy() -> Strategy:
    return Strategy(StrategyType.QUICK, 1, 5, 1, False, 30)


def standard_strategy() -> Strategy:
    return Strategy(StrategyType.STANDARD, 3, 5, 1, False, 60)


def deep_strategy() -> Strategy:
    return Strategy(StrategyType.DEEP, 5, 30, 3, True, 180)


def strategy_for(name: str) -> Strategy:
    return {
        "quick": quick_strategy,
        "standard": standard_strategy,
        "deep": deep_strategy,
    }.get(name, standard_strategy)()


# --------------------------------------------------------------------------- #
# Query — port of domain/query.go
# --------------------------------------------------------------------------- #

MAX_QUERY_LENGTH = 1000


@dataclass
class QueryRequest:
    user_id: int
    text: str
    strategy: Strategy
    only_reliable: bool = False

    def validate(self) -> None:
        if not self.text.strip():
            raise ErrEmptyQuery
        if len(self.text) > MAX_QUERY_LENGTH:
            raise ErrQueryTooLong
        self.strategy.validate()

    def sanitize(self) -> None:
        self.text = self.text.strip()
        if len(self.text) > MAX_QUERY_LENGTH:
            self.text = self.text[:MAX_QUERY_LENGTH]


@dataclass
class UsageMetrics:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_requests: int = 0
    search_requests: int = 0     # обращений к поисковому провайдеру (мимо кеша)
    cost_usd: float = 0.0


@dataclass
class SourceRef:
    marker: str
    title: str
    url: str
    content: str
    trust_level: TrustLevel
    segment: str = ""  # какой сегмент нашёл источник (провенанс)


@dataclass
class QueryResponse:
    text: str
    sources: List[SourceRef] = field(default_factory=list)
    usage: UsageMetrics = field(default_factory=UsageMetrics)


# --------------------------------------------------------------------------- #
# Critic — port of domain/critic.go
# --------------------------------------------------------------------------- #

@dataclass
class CriticResult:
    approved: bool = False
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    confidence: float = 0.0
    needs_search: bool = False
    search_queries: List[str] = field(default_factory=list)

    def has_critical_issues(self) -> bool:
        return len(self.issues) > 0

    def needs_revision(self) -> bool:
        return (not self.approved) or bool(self.issues) or bool(self.suggestions)

    def needs_revision_strict(self, strict_mode: bool) -> bool:
        return (not self.approved) or bool(self.issues) or (strict_mode and bool(self.suggestions))


@dataclass
class CriticConfig:
    max_retries: int = 2
    strict_mode: bool = False

    def validate(self) -> None:
        if self.max_retries < 0:
            raise ErrInvalidMaxRetries
        if self.max_retries > 10:
            raise ErrMaxRetriesExceeded


# --------------------------------------------------------------------------- #
# World model — port of domain/worldmodel.go
# --------------------------------------------------------------------------- #

class EntityType(str, Enum):
    COMPANY = "company"
    PERSON = "person"
    CONCEPT = "concept"
    PRODUCT = "product"
    MARKET = "market"

    @classmethod
    def is_valid(cls, value: str) -> bool:
        return value in {e.value for e in cls}


@dataclass
class Fact:
    id: str
    user_id: int
    content: str
    source_url: str = ""
    confidence: float = 1.0
    extracted_at: Optional[datetime] = None


@dataclass
class Entity:
    id: str
    user_id: int
    name: str
    type: EntityType
    attributes: Dict[str, str] = field(default_factory=dict)
    first_seen_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None


@dataclass
class ResearchSession:
    id: str
    user_id: int
    question: str
    strategy: str
    created_at: Optional[datetime] = None


def extract_domain(url: str) -> str:
    """Port of service/query.go extractDomain — bare host without scheme/www/path."""
    url = re.sub(r"^https?://", "", url)
    slash = url.find("/")
    if slash != -1:
        url = url[:slash]
    if url.startswith("www."):
        url = url[4:]
    return url
