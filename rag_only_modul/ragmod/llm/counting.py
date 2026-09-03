"""Lightweight LLM call counter.

Replaces the Go Prometheus/usage-metering layer (internal/llm/metered.go +
usage_context.go), which is dropped per the port plan. This only tallies the number of
LLM requests so the CLI can show it in verbose mode; nothing is exported anywhere.
Token/cost accounting is not attempted (the OpenAI usage object is not threaded through
the str-only LLMClient interface).
"""

from __future__ import annotations


class CountingLLM:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0

    def complete_with_system(self, system: str, prompt: str) -> str:
        self.calls += 1
        return self._inner.complete_with_system(system, prompt)
