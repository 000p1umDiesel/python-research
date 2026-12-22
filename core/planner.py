"""Планировщик запроса — что искать, кем анализировать и какой формы ждать отчёт.

Структурная копия ``core/critic.py`` и ``core/judge.py``: строгий JSON от LLM,
``extract_json``, ленивый разбор, безопасный фолбэк. Третья реализация одного и того
же паттерна в проекте — намеренно, ради узнаваемости.

Отличие фолбэка от судьи: у судьи безопасная сторона — «идти в веб», здесь
безопасная сторона — «вести себя как раньше». Поэтому нераспарсенный ответ даёт
``STATIC_PLAN`` — пустые сегменты/агенты/секции (то есть все сегменты, keyword-роутинг
агентов, полный продуктовый бриф), ровно как работал конвейер до появления плана.

Каждое поле проверяется ОТДЕЛЬНО и откатывается само по себе, а не роняет весь план.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import company, prompts
from .critic import extract_json
from .profiles import PLAN_EXAMPLES
from .segments import segment_title

logger = logging.getLogger("core.planner")

# Закрытый набор булевых флагов формы отчёта. Это единственное место, где форма
# не зависит от фантазии модели: по этим флагам код включает или не включает блоки
# правил и таблицы (уровень 1 принуждения).
NEEDS_KEYS = ("kpi", "hiring_plan", "salary_bands", "repos", "scenarios", "risks")

# Флаги, которые делают вопрос «продуктовым»: при любом из них в отчёт едет
# продуктовый бриф, при всех выключенных — технический блок.
PRODUCT_NEEDS = ("kpi", "hiring_plan", "salary_bands", "scenarios")

# Разделы, которые ТРЕБУЕТ включённый блок правил (``core/templates/brief_*.md``).
# Уровень 2 принуждения (список разделов) обязан знать про уровень 1 (флаги), иначе
# код воюет сам с собой: ``brief_risks.md`` просит «Допущения и риски»,
# ``brief_sections.tmpl`` этого раздела не перечисляет, а ``_structural_issues``
# объявляет его лишним — и критик гоняет переписывание между двумя требованиями.
# Порядок ключей = порядок, в котором блоки идут в ``company.brief_rules``.
# ``salary_bands`` здесь нет: он добавляет столбец в таблицу команды, а не раздел.
NEEDS_SECTIONS: Dict[str, Tuple[str, ...]] = {
    "kpi": ("Продуктовые гипотезы", "Метрики"),
    "hiring_plan": ("План реализации", "Команда и численность"),
    "scenarios": ("Сценарии реализации",),
    "repos": ("Открытые репозитории",),
    "risks": ("Допущения и риски",),
}

MAX_INTENT_LEN = 120
MAX_FOCUS_LEN = 400
MAX_COMPANIES_PER_SEGMENT = 5
MAX_SECTIONS = 8
MIN_SECTIONS = 2


def normalize_heading(title: str) -> str:
    """Нормализация для нечёткого сравнения заголовка с разделом плана."""
    cleaned = re.sub(r"[^0-9a-zа-яё ]+", " ", title.lower().replace("ё", "е"))
    return " ".join(cleaned.split())


def headings_match(a: str, b: str) -> bool:
    """«Метрики качества» и «Метрики качества и как их мерить» — один раздел."""
    if not a or not b:
        return False
    return a == b or a in b or b in a


@dataclass(frozen=True)
class SegmentPlan:
    key: str
    focus: str = ""
    companies: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class QueryPlan:
    intent: str = ""
    segments: List[SegmentPlan] = field(default_factory=list)
    agents: List[str] = field(default_factory=list)
    sections: List[dict] = field(default_factory=list)
    needs: Dict[str, bool] = field(default_factory=dict)
    # план не распарсился — работаем ровно как до планировщика
    is_fallback: bool = False

    def need(self, key: str) -> bool:
        return bool(self.needs.get(key, False))

    def is_product(self) -> bool:
        """Продуктовый ли это вопрос (нужен бриф с KPI/планом/командой/сценариями)."""
        return any(self.need(k) for k in PRODUCT_NEEDS)

    def section_titles(self) -> List[str]:
        titles = []
        for s in self.sections:
            title = str(s.get("title", "") or "").strip()
            if title:
                titles.append(title)
        return titles

    def expected_sections(self) -> List[str]:
        """Все разделы отчёта: разделы плана плюс те, что тянут за собой флаги.

        Один список на два потребителя — ``company.brief_rules`` (что печатать в
        ``brief_sections.tmpl``) и ``pipeline._structural_issues`` (что считать
        лишним в ответе). Пока их было два, включённый флаг требовал раздела,
        которого не было в плане, и тот же раздел объявлялся лишним.

        Пусто, если план разделы не навязывает (фолбэк) — тогда структуру отчёта
        по-прежнему определяют только блоки правил.
        """
        titles = self.section_titles()
        if not titles:
            return []
        normalized = [normalize_heading(t) for t in titles]
        for key, implied in NEEDS_SECTIONS.items():
            if not self.need(key):
                continue
            for title in implied:
                norm = normalize_heading(title)
                if any(headings_match(norm, seen) for seen in normalized):
                    continue
                titles.append(title)
                normalized.append(norm)
        return titles

    def conflicts(self) -> List[str]:
        """Разделы, которые план просит вопреки собственным флагам.

        Сверка точная, а не нечёткая (``headings_match``): «Метрики качества и как
        их мерить» при ``kpi=false`` — законный технический раздел, а вот дословные
        «Метрики» или «Команда и численность» при выключенном флаге означают, что
        план сам себе противоречит. Молча не правим: заголовок конкретнее булева
        флага, поэтому решает человек — мы только показываем расхождение.
        """
        planned = {normalize_heading(t): t for t in self.section_titles()}
        out = []
        for key, implied in NEEDS_SECTIONS.items():
            if self.need(key):
                continue
            for title in implied:
                original = planned.get(normalize_heading(title))
                if original:
                    out.append(f"раздел «{original}» просит то, что выключено "
                               f"флагом {key}=false")
        return out

    def segment_for(self, key: str) -> Optional[SegmentPlan]:
        for s in self.segments:
            if s.key == key:
                return s
        return None

    def describe(self) -> List[str]:
        """Человекочитаемый план для ``/verbose`` (по строке на аспект)."""
        lines = []
        if self.is_fallback:
            lines.append("план не построен — работаем по-старому (все сегменты, "
                         "keyword-роутинг агентов, полный продуктовый бриф)")
        if self.intent:
            lines.append(f"тип запроса: {self.intent}")
        if self.segments:
            for s in self.segments:
                extra = f" · компании: {', '.join(s.companies)}" if s.companies else ""
                lines.append(f"сегмент {s.key} ({segment_title(s.key)}): "
                             f"{s.focus or 'без уточнения'}{extra}")
        else:
            lines.append("сегменты: все (фолбэк)")
        lines.append(f"агенты: {', '.join(self.agents) if self.agents else 'по ключевым словам (фолбэк)'}")
        titles = self.section_titles()
        lines.append(f"разделы: {'; '.join(titles) if titles else 'по умолчанию (фолбэк)'}")
        lines.append("нужно: " + ", ".join(
            f"{k}={'да' if self.need(k) else 'нет'}" for k in NEEDS_KEYS))
        added = [t for t in self.expected_sections() if t not in titles]
        if added:
            lines.append("разделы, добавленные флагами: " + "; ".join(added))
        lines.extend(f"противоречие в плане: {c}" for c in self.conflicts())
        return lines


# Сегодняшнее поведение целиком: сегменты не сужаем, агентов выбирает keyword-роутинг,
# секции не навязываем, продуктовый бриф — весь. Используется при PLANNER_DISABLED=1,
# при отсутствии LLM и при нераспарсенном ответе планировщика.
STATIC_PLAN = QueryPlan(
    intent="",
    segments=[],
    agents=[],
    sections=[],
    needs={k: True for k in NEEDS_KEYS},
    is_fallback=True,
)


class PlanService:
    """Строит план один раз на запрос (шаг 0 конвейера)."""

    def __init__(self, llm_client) -> None:
        self._llm = llm_client

    def build(self, question: str, seg_map: dict, world_context: str = "") -> QueryPlan:
        if self._llm is None:
            return STATIC_PLAN
        user_prompt = self._build_prompt(question, seg_map, world_context)
        system_prompt = prompts.render(
            "planner_system.md",
            {"Needs": ", ".join(NEEDS_KEYS), "Examples": _examples_text()},
        )
        response = self._llm.complete_with_system(system_prompt, user_prompt)
        plan = parse_plan(response, seg_map)
        logger.info("план: intent=%r сегменты=%s агенты=%s разделов=%d фолбэк=%s",
                    plan.intent, [s.key for s in plan.segments], plan.agents,
                    len(plan.sections), plan.is_fallback)
        return plan

    @staticmethod
    def _build_prompt(question: str, seg_map: dict, world_context: str) -> str:
        segments = []
        for key, info in seg_map.items():
            companies = info.get("companies", [])
            segments.append({
                "Key": key,
                "Title": segment_title(key),
                "Companies": ", ".join(companies),
            })
        from .agents.specializations import agent_catalog
        return prompts.render(
            "planner_user.tmpl",
            {
                "Question": question,
                "Segments": segments,
                "Agents": agent_catalog(),
                "Company": company.profile_text(),
                "Context": world_context,
            },
        )


# --------------------------------------------------------------------------- #
# Разбор и проверка
# --------------------------------------------------------------------------- #

def parse_plan(llm_response: str, seg_map: dict) -> QueryPlan:
    """Разобрать ответ планировщика. Кривой JSON целиком -> STATIC_PLAN."""
    try:
        data = json.loads(extract_json(llm_response))
    except json.JSONDecodeError:
        logger.warning("не удалось разобрать план как JSON: %r", llm_response)
        return STATIC_PLAN
    if not isinstance(data, dict):
        logger.warning("план — не объект: %r", llm_response)
        return STATIC_PLAN
    return plan_from_dict(data, seg_map)


def plan_from_dict(data: dict, seg_map: dict) -> QueryPlan:
    """Проверить каждое поле по отдельности; негодное откатить само по себе."""
    return QueryPlan(
        intent=_clean_intent(data.get("intent")),
        segments=_clean_segments(data.get("segments"), seg_map),
        agents=_clean_agents(data.get("agents")),
        sections=_clean_sections(data.get("sections")),
        needs=_clean_needs(data.get("needs")),
        is_fallback=False,
    )


def _clean_intent(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:MAX_INTENT_LEN]


def _clean_segments(value: Any, seg_map: dict) -> List[SegmentPlan]:
    """Оставить только реально существующие ключи сегментов.

    Пустое пересечение -> пустой список, то есть все сегменты (сегодняшнее поведение):
    сузить набор до нуля хуже, чем не сужать вовсе.
    """
    if not isinstance(value, list):
        return []
    out: List[SegmentPlan] = []
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "") or "").strip()
        if key not in seg_map or key in seen:
            continue
        seen.add(key)
        known = seg_map[key].get("companies", [])
        out.append(SegmentPlan(
            key=key,
            focus=_clean_focus(item.get("focus")),
            companies=_clean_companies(item.get("companies"), known),
        ))
    return out


def _clean_focus(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:MAX_FOCUS_LEN]


def _clean_companies(value: Any, known: List[str]) -> List[str]:
    """Только компании самого сегмента: выдуманный бренд сузил бы выдачу впустую."""
    if not isinstance(value, list):
        return []
    by_lower = {c.lower(): c for c in known}
    out: List[str] = []
    for item in value:
        name = str(item or "").strip().lower()
        real = by_lower.get(name)
        if real and real not in out:
            out.append(real)
        if len(out) >= MAX_COMPANIES_PER_SEGMENT:
            break
    return out


def _clean_agents(value: Any) -> List[str]:
    from .agents.specializations import AGENT_TYPES
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for item in value:
        name = str(item or "").strip().lower()
        if name in AGENT_TYPES and name not in out:
            out.append(name)
    return out


def _clean_sections(value: Any) -> List[dict]:
    if not isinstance(value, list):
        return []
    out: List[dict] = []
    seen = set()
    for item in value:
        if isinstance(item, str):
            item = {"title": item}
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "") or "").strip()
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())
        must = [str(m).strip() for m in (item.get("must_include") or [])
                if str(m).strip()] if isinstance(item.get("must_include"), list) else []
        out.append({"title": title, "must_include": must})
        if len(out) >= MAX_SECTIONS:
            break
    if len(out) < MIN_SECTIONS:
        return []
    return out


def _clean_needs(value: Any) -> Dict[str, bool]:
    """Недостающий ключ берётся из статического фолбэка (то есть «включено»)."""
    needs = dict(STATIC_PLAN.needs)
    if not isinstance(value, dict):
        return needs
    for key in NEEDS_KEYS:
        if key in value:
            needs[key] = bool(value[key])
    return needs


def _examples_text() -> str:
    """Примеры планов для промпта — компактный JSON, по одному на строку."""
    return "\n\n".join(
        json.dumps(example, ensure_ascii=False, indent=2) for example in PLAN_EXAMPLES
    )
