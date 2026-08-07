"""Search abstraction — port of internal/search/search.go.

The core builds a ``SearchRequest`` and consumes ``SearchResult`` objects; it never
knows which provider fulfils the request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, runtime_checkable


class SearchError(Exception):
    """Base search error."""


class UnauthorizedError(SearchError):
    """Invalid API key."""


class RateLimitError(SearchError):
    """Rate limit exceeded."""


class EmptyResultsError(SearchError):
    """No results found."""


@dataclass
class SearchRequest:
    query: str
    include_domains: List[str] = field(default_factory=list)
    exclude_domains: List[str] = field(default_factory=list)
    max_results: int = 5
    search_depth: str = "basic"  # "basic" | "advanced"
    time_range: str = ""
    topic: str = ""


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float = 0.0
    published_date: str = ""
    segment: str = ""  # провенанс: поиск какого сегмента нашёл результат


@dataclass
class SearchResponse:
    query: str
    results: List[SearchResult] = field(default_factory=list)
    response_time: float = 0.0


@runtime_checkable
class SearchClient(Protocol):
    def search(self, req: SearchRequest) -> SearchResponse:
        ...
