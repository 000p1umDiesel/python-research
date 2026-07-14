"""Offline mock search client — returns a couple of deterministic results so the
pipeline can run without a Tavily key. Deviation from the Go mock is intentional
(the Go mock has no default results); flagged per the port plan."""

from __future__ import annotations

from .base import SearchRequest, SearchResponse, SearchResult


class MockSearchClient:
    def search(self, req: SearchRequest) -> SearchResponse:
        results = [
            SearchResult(
                title="Mock source A",
                url="https://example.com/a",
                content=f"Mock content A relevant to: {req.query}",
                score=0.9,
            ),
            SearchResult(
                title="Mock source B",
                url="https://example.org/b",
                content=f"Mock content B relevant to: {req.query}",
                score=0.7,
            ),
        ]
        return SearchResponse(query=req.query, results=results, response_time=0.01)
