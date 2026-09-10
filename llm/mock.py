"""Offline mock LLM.

The Go mock (internal/llm/mock) is a static test double returning one fixed string.
That is fine for unit tests but would stall the CLI's multi-stage loop (which needs
valid JSON back from expansion / critic / extraction). This mock is therefore
*prompt-aware*: it inspects the system prompt and returns a plausible, well-formed
response for each pipeline stage so the whole control loop can be exercised offline.

NOTE: this is an intentional deviation from the Go static mock — flagged per the
port plan. It changes nothing in the real (OpenAI) path.
"""

from __future__ import annotations

import json
import re


class MockLLMClient:
    def __init__(self) -> None:
        self.call_count = 0

    def complete_with_system(self, system: str, prompt: str) -> str:
        self.call_count += 1
        s = system.lower()

        # Query expansion -> JSON list of queries. Фокус и компании сегмента
        # вплетаются в запрос, чтобы сегменты не схлопывались в один ключ кеша:
        # иначе офлайн-прогон показывает вчетверо меньше поисковых запросов, чем есть.
        if "оптимизатор поисковых запросов" in s or "search query" in s:
            return json.dumps({"queries": [
                " ".join(filter(None, [
                    "fintech overview 2026",
                    _after(s, "фокус этого сегмента (из плана запроса):"),
                    _after(s, "компании этого сегмента:"),
                    _after(s, "площадки этого сегмента:"),
                ]))[:200]
            ]}, ensure_ascii=False)

        # Планировщик запроса -> план по реально доступным сегментам и агентам:
        # так офлайн-прогон проходит НЕ фолбэк-ветку, а нормальную.
        if "планировщик исследовательского запроса" in s:
            return _mock_plan(prompt)

        # Critic -> approve, no further search
        if "критический рецензент" in s or "critical reviewer" in s:
            return json.dumps(
                {
                    "approved": True,
                    "issues": [],
                    "suggestions": [],
                    "confidence": 0.8,
                    "needs_search": False,
                    "search_queries": [],
                }
            )

        # Судья достаточности документов -> «мало, идём в веб» с одним пробелом:
        # так офлайн-прогон проходит и ветку RAG, и ветку веб-дополнения.
        if "судья достаточности" in s or "judge of internal document sufficiency" in s:
            return json.dumps(
                {
                    "sufficient": False,
                    "confidence": 0.4,
                    "reason": "mock: во фрагментах нет свежих рыночных данных",
                    "gaps": ["объем российского финтех-рынка в 2026 году"],
                },
                ensure_ascii=False,
            )

        # Fact/entity extraction -> empty-but-valid JSON
        if "извлечен" in s and "факт" in s:
            return json.dumps({"facts": [], "entities": []})

        # Routing planner -> JSON subtasks (only hit when planner enabled)
        if "routing planner" in s:
            return json.dumps({"subtasks": []})

        # Analyst / agent / synthesizer -> plain text answer with source markers
        return (
            "Это mock-ответ для локального прогона пайплайна. "
            "Ключевой тезис подтверждается источниками [S1] и [S2].\n\n"
            "Инсайты:\n"
            "- Первый ключевой инсайт\n"
            "- Второй ключевой инсайт\n"
        )


def _after(text: str, marker: str, limit: int = 80) -> str:
    """Хвост строки после маркера (маркер ищется в нижнем регистре)."""
    idx = text.find(marker)
    if idx == -1:
        return ""
    return text[idx + len(marker):].split("\n", 1)[0].strip()[:limit]


def _mock_plan(user_prompt: str) -> str:
    """План из первых двух доступных сегментов и агентов, перечисленных в промпте."""
    segments = re.findall(r"^- ([a-z_]+) — ", user_prompt, re.MULTILINE)
    # первый блок промпта — сегменты, второй — агенты; агенты известны поимённо
    known_agents = [k for k in ("tech", "market", "regulatory", "trends") if k in segments]
    seg_keys = [k for k in segments if k not in known_agents][:2]
    return json.dumps({
        "intent": "mock: план для офлайн-прогона",
        "segments": [{"key": k, "focus": f"что искать в сегменте {k}", "companies": []}
                     for k in seg_keys],
        "agents": known_agents[:2] or ["tech"],
        "sections": [{"title": "Ключевые выводы"}, {"title": "Что это значит для нас"}],
        "needs": {"kpi": False, "hiring_plan": False, "salary_bands": False,
                  "repos": "oss" in seg_keys, "scenarios": False, "risks": True},
    }, ensure_ascii=False)
