"""Профиль компании-заказчика и продуктовые правила отчёта.

Два сквозных куска текста, которые подмешиваются во ВСЕ промпты генерации ответа:

* ``profile_text()``  — кто заказывает отчёт и в какой горизонт планирует
  («амбициозная технологическая компания из России», срок реализации до 1 года).
  Дефолт лежит в ``core/templates/company_context.md``; его можно переопределить,
  положив свой текст в ``data/company_profile.md`` — код при этом менять не нужно.
* ``brief_rules(plan)`` — требования к форме отчёта, СОБРАННЫЕ ПОД КОНКРЕТНЫЙ ЗАПРОС
  из блоков ``core/templates/brief_*.md`` по булевым флагам ``plan.needs``. Раньше это
  был один неизменный текст (``product_rules()``), из-за чего KPI, план на 12 месяцев и
  вилки окладов приезжали и в ответ на чисто технический вопрос. Сюда же вынесены
  организационные последствия внедрения (``brief_org_impact.md``, «что менять в
  процессах, командах, численности»): они включаются только для продуктовых запросов —
  запуск нового продукта, сбор команды и проекта под него. Раньше этот пункт был жёстко
  зашит в «Структуру ответа» шести базовых промптов и требовал численность персонала
  даже там, где ``brief_tech.md`` её прямо запрещает.
  Список разделов берётся из ``plan.expected_sections()`` — план ПЛЮС разделы,
  которых требуют включённые флаги; иначе уровень 1 и уровень 2 требуют разного.

Единой точки сборки итогового ответа в пайплайне нет (агент → синтезатор → критик →
переписывание → блок сегментов), поэтому оба текста подставляются в каждом месте
рендеринга промпта. Замена ``product_rules`` на ``brief_rules`` обязана быть полной:
критик видит правила ПОСЛЕДНИМ и переписывает готовый ответ, поэтому частичная замена
бессмысленна — критик вернёт то, что убрал синтезатор.

Отключается флагами окружения ``COMPANY_CONTEXT_DISABLED`` и ``PRODUCT_RULES_DISABLED``
(как и остальные флаги — читаются на месте, без правки ``config.py``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

from . import prompts
from .config import env_bool

logger = logging.getLogger("core.company")

# Переопределение профиля пользователем: python/data/company_profile.md
# (та же конвенция пути, что у Config.data_dir).
_OVERRIDE_PATH = Path(__file__).resolve().parent.parent / "data" / "company_profile.md"

_profile_cache: Optional[str] = None
_block_cache: Dict[str, str] = {}

# Продуктовые блоки в порядке следования в отчёте: флаг плана -> файл шаблона.
# Порядок здесь и есть порядок разделов брифа, поэтому это список, а не словарь.
_PRODUCT_BLOCKS = (
    ("kpi", "brief_kpi.md"),
    ("hiring_plan", "brief_plan.md"),
    ("salary_bands", "brief_salary.md"),
    ("scenarios", "brief_scenarios.md"),
)


def _block(name: str) -> str:
    """Текст блока правил (кешируется: за прогон он читается до шести раз)."""
    if name not in _block_cache:
        _block_cache[name] = prompts.text(name)
    return _block_cache[name]


def profile_text() -> str:
    """Профиль заказчика отчёта; пустая строка, если контекст выключен флагом."""
    global _profile_cache
    if env_bool("COMPANY_CONTEXT_DISABLED"):
        return ""
    if _profile_cache is None:
        _profile_cache = _load_profile()
    return _profile_cache


def brief_rules(plan=None) -> str:
    """Требования к форме отчёта под конкретный план запроса.

    Уровень 1 принуждения (детерминированный): блоки правил включаются булевыми
    флагами ``plan.needs``, модель в этом не участвует. Уровень 2 (промптовый):
    список разделов из ``plan.sections`` идёт в текст ВМЕСТЕ С ЗАПРЕТОМ добавлять
    свои — позитивный список без запрета работает хуже, модель дописывает «полезное».

    ``plan is None`` или фолбэк-план — прежнее поведение: весь продуктовый бриф с
    самостоятельной оценкой «продуктовый ли вопрос».
    Пустая строка, если правила выключены флагом ``PRODUCT_RULES_DISABLED``.
    """
    if env_bool("PRODUCT_RULES_DISABLED"):
        return ""
    if plan is None:
        from .planner import STATIC_PLAN
        plan = STATIC_PLAN

    parts = []

    # Разделы берём у плана вместе с теми, что тянут за собой включённые флаги
    # (``QueryPlan.expected_sections``). Раньше здесь стоял голый
    # ``plan.section_titles()``: ``brief_risks.md`` требовал «Допущения и риски»,
    # список разделов его не называл, и ``_structural_issues`` объявлял тот же
    # раздел лишним — критик получал два взаимоисключающих замечания и гонял
    # переписывание по кругу.
    titles = plan.expected_sections()
    if titles:
        must = {s["title"]: ", ".join(s.get("must_include") or [])
                for s in plan.sections if s.get("title")}
        parts.append(prompts.render("brief_sections.tmpl", {"Sections": [
            {"Title": t, "MustInclude": must.get(t, "")} for t in titles
        ]}))

    if plan.is_product():
        # при фолбэке модель сама решает, продуктовый ли вопрос (как было раньше);
        # при живом плане это уже решено — формулировка утвердительная
        parts.append(_block("brief_intro_auto.md" if plan.is_fallback
                            else "brief_intro_plan.md"))
        # Организационные последствия внедрения (что менять в процессах, командах,
        # численности). Раньше это был жёстко зашитый пункт «Структуры ответа» в
        # шести базовых промптах — он ехал в КАЖДЫЙ запрос и требовал численность
        # персонала одновременно с brief_tech.md, который её запрещает. Модель
        # выполняла требование, стоявшее выше запрета, и технический отчёт
        # обрастал составом команды.
        parts.append(_block("brief_org_impact.md"))
        for key, name in _PRODUCT_BLOCKS:
            if plan.need(key):
                parts.append(_block(name))
    else:
        parts.append(_block("brief_tech.md"))

    if plan.need("repos"):
        parts.append(_block("brief_repos.md"))
    if plan.need("risks"):
        parts.append(_block("brief_risks.md"))

    parts.append(_block("brief_common.md"))
    return "\n\n".join(p for p in parts if p)


def reset_cache() -> None:
    """Сбросить кеш (нужно, если профиль правили во время работы приложения)."""
    global _profile_cache
    _profile_cache = None
    _block_cache.clear()


def _load_profile() -> str:
    if _OVERRIDE_PATH.exists():
        try:
            custom = _OVERRIDE_PATH.read_text("utf-8").strip()
        except OSError as exc:  # noqa: BLE001
            logger.warning("не удалось прочитать %s: %s", _OVERRIDE_PATH, exc)
        else:
            if custom:
                return custom
    return prompts.text("company_context.md")
