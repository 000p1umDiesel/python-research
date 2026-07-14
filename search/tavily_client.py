"""Tavily search adapter — replaces the Go SearXNG/Tavily HTTP clients.

Uses the official ``tavily-python`` SDK. The request/response shape mirrors
internal/search/tavily/client.go (include/exclude domains, max_results, depth,
time_range, topic; include_answer/raw_content disabled).
"""

from __future__ import annotations

import logging

from .base import (
    EmptyResultsError,
    RateLimitError,
    SearchError,
    SearchRequest,
    SearchResponse,
    SearchResult,
    UnauthorizedError,
)

logger = logging.getLogger("search.tavily")


class TavilySearchClient:
    def __init__(self, api_key: str) -> None:
        try:
            from tavily import TavilyClient
        except ImportError as exc:  # pragma: no cover - import guard
            raise SearchError(
                "tavily package is not installed — run `pip install tavily-python`"
            ) from exc

        if not api_key:
            raise UnauthorizedError("TAVILY_API_KEY is required")
        self._client = TavilyClient(api_key=api_key)

    def search(self, req: SearchRequest) -> SearchResponse:
        max_results = req.max_results or 5
        depth = req.search_depth or "basic"

        # Only pass optional filters when set, mirroring the Go omitempty behaviour.
        kwargs = {
            "query": req.query,
            "search_depth": depth,
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        if req.include_domains:
            kwargs["include_domains"] = req.include_domains
        if req.exclude_domains:
            kwargs["exclude_domains"] = req.exclude_domains
        if req.time_range:
            kwargs["time_range"] = req.time_range
        if req.topic:
            kwargs["topic"] = req.topic

        try:
            raw = self._client.search(**kwargs)
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors
            raise _classify(exc) from exc

        results = [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                content=item.get("content", ""),
                score=float(item.get("score", 0.0) or 0.0),
                published_date=item.get("published_date", "") or "",
            )
            for item in raw.get("results", [])
        ]

        if not results:
            raise EmptyResultsError("no results found")

        return SearchResponse(
            query=raw.get("query", req.query),
            results=results,
            response_time=float(raw.get("response_time", 0.0) or 0.0),
        )


def _classify(exc: Exception) -> SearchError:
    text = str(exc).lower()
    if "401" in text or "unauthorized" in text or "invalid api key" in text:
        return UnauthorizedError(str(exc))
    if "429" in text or "rate limit" in text:
        return RateLimitError(str(exc))
    return SearchError(str(exc))
