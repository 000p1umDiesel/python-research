"""Critic / reflection — port of internal/service/critic.go.

Reviews an answer against its sources and returns a structured verdict (approved,
issues, suggestions, confidence, needs_search, search_queries). The iterative
review-loop that consumes this lives in pipeline.py (port of reviewWithCritic).
"""

from __future__ import annotations

import json
import logging
from typing import List

from search.base import SearchResult

from . import company, prompts
from .models import CriticConfig, CriticResult

logger = logging.getLogger("core.critic")


def critic_system_prompt(brief_rules: str = "", product_check: bool = True) -> str:
    """Системный промпт критика.

    Правила отчёта подмешиваются на месте (а не на импорте модуля): они зависят от
    плана запроса, а флаги окружения читаются в рантайме. ``product_check`` включает
    отдельный пункт проверки продуктовой полноты — на непродуктовом вопросе он
    заставлял бы критика требовать KPI и план на 12 месяцев там, где их не просили.
    """
    return prompts.render("critic_system.md", {
        "ProductRules": brief_rules,
        "ProductCheck": product_check,
    })


class CriticService:
    def __init__(self, llm_client, config: CriticConfig) -> None:
        self._llm = llm_client
        self._config = config

    def review(self, answer: str, sources: List[SearchResult], question: str,
               brief_rules: str = "", product_check: bool = True) -> CriticResult:
        logger.info("reviewing answer: len=%d sources=%d", len(answer), len(sources))
        user_prompt = self._build_prompt(answer, sources, question)
        response = self._llm.complete_with_system(
            critic_system_prompt(brief_rules, product_check), user_prompt)
        result = self._parse_response(response)
        logger.info(
            "review completed: approved=%s issues=%d confidence=%.2f",
            result.approved, len(result.issues), result.confidence,
        )
        return result

    def _build_prompt(self, answer: str, sources: List[SearchResult], question: str) -> str:
        source_items = []
        for i, src in enumerate(sources):
            content = src.content
            if len(content) > 1500:
                content = content[:1500] + "..."
            source_items.append(
                {"Index": i + 1, "Title": src.title, "URL": src.url, "Content": content}
            )
        return prompts.render(
            "critic_user.tmpl",
            {
                "Question": question,
                "Sources": source_items,
                "Answer": answer,
                "Company": company.profile_text(),
            },
        )

    @staticmethod
    def _parse_response(llm_response: str) -> CriticResult:
        json_str = extract_json(llm_response)
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("failed to parse critic response as JSON: %r", llm_response)
            # Go fallback: approve with low confidence so the loop terminates safely.
            return CriticResult(
                approved=True,
                issues=["critic_parse_failed: could not parse LLM response"],
                suggestions=[],
                confidence=0.3,
                needs_search=False,
                search_queries=[],
            )
        return CriticResult(
            approved=bool(data.get("approved", False)),
            issues=data.get("issues", []) or [],
            suggestions=data.get("suggestions", []) or [],
            confidence=float(data.get("confidence", 0.0) or 0.0),
            needs_search=bool(data.get("needs_search", False)),
            search_queries=data.get("search_queries", []) or [],
        )


def extract_json(s: str) -> str:
    """Brace-matching JSON extraction (port of critic.go extractJSON)."""
    start = s.find("{")
    if start == -1:
        return s
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return s[start:]
