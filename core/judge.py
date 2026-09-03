"""Судья достаточности локальных документов.

Решает, хватает ли фрагментов из векторной БД, чтобы ответить на вопрос, или
нужно дополнить их поиском в интернете. Структурно повторяет core/critic.py:
строгий JSON от LLM + безопасный фолбэк при кривом ответе.

Ключевое отличие от критика: при неудачном парсинге критик одобряет ответ (чтобы
цикл ревью завершился), а судья — наоборот, отправляет в веб. Здесь безопасная
сторона — добрать данных, а не выдать ответ по нерелевантным фрагментам.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import List

from search.base import SearchResult

from . import company, prompts
from .critic import extract_json

logger = logging.getLogger("core.judge")

MAX_GAPS = 5
MAX_SOURCE_CONTENT = 1500


@dataclass
class JudgeResult:
    sufficient: bool = False
    confidence: float = 0.0
    reason: str = ""
    gaps: List[str] = field(default_factory=list)

    def needs_web(self, min_confidence: float) -> bool:
        """Идти ли в интернет: либо судья сказал «мало», либо он не уверен."""
        return (not self.sufficient) or self.confidence < min_confidence


def judge_system_prompt() -> str:
    """Системный промпт судьи.

    Рендерится на каждый вызов (как в critic.py), чтобы флаги окружения читались
    в рантайме. Продуктовые правила сюда намеренно не подмешиваются: судья
    оценивает фактуру, а не форму отчёта.
    """
    return prompts.text("judge_system.md")


class JudgeService:
    def __init__(self, llm_client) -> None:
        self._llm = llm_client

    def review(self, question: str, answer: str,
               sources: List[SearchResult]) -> JudgeResult:
        logger.info("судья: len(answer)=%d sources=%d", len(answer), len(sources))
        user_prompt = self._build_prompt(question, answer, sources)
        response = self._llm.complete_with_system(judge_system_prompt(), user_prompt)
        result = self._parse_response(response)
        logger.info(
            "вердикт судьи: sufficient=%s confidence=%.2f gaps=%d reason=%s",
            result.sufficient, result.confidence, len(result.gaps), result.reason,
        )
        return result

    def _build_prompt(self, question: str, answer: str,
                      sources: List[SearchResult]) -> str:
        source_items = []
        for i, src in enumerate(sources):
            content = src.content
            if len(content) > MAX_SOURCE_CONTENT:
                content = content[:MAX_SOURCE_CONTENT] + "..."
            source_items.append(
                {"Index": i + 1, "Title": src.title, "URL": src.url, "Content": content}
            )
        return prompts.render(
            "judge_user.tmpl",
            {
                "Question": question,
                "Sources": source_items,
                "Answer": answer,
                "Company": company.profile_text(),
            },
        )

    @staticmethod
    def _parse_response(llm_response: str) -> JudgeResult:
        json_str = extract_json(llm_response)
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("не удалось разобрать ответ судьи как JSON: %r", llm_response)
            # безопасный фолбэк: идём в веб
            return JudgeResult(
                sufficient=False,
                confidence=0.3,
                reason="judge_parse_failed: ответ судьи не разобран, идём в интернет",
                gaps=[],
            )

        gaps = [str(g).strip() for g in (data.get("gaps") or []) if str(g).strip()]
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return JudgeResult(
            sufficient=bool(data.get("sufficient", False)),
            confidence=max(0.0, min(1.0, confidence)),
            reason=str(data.get("reason", "") or ""),
            gaps=gaps[:MAX_GAPS],
        )
