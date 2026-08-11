"""Профиль компании-заказчика и продуктовые правила отчёта.

Два сквозных куска текста, которые подмешиваются во ВСЕ промпты генерации ответа:

* ``profile_text()``  — кто заказывает отчёт и в какой горизонт планирует
  («амбициозная технологическая компания из России», срок реализации до 1 года).
  Дефолт лежит в ``core/templates/company_context.md``; его можно переопределить,
  положив свой текст в ``data/company_profile.md`` — код при этом менять не нужно.
* ``product_rules()`` — обязательные разделы для продуктовых вопросов (гипотезы,
  KPI/OKR, план с точками контроля, численность и оплата труда, сценарии, таблицы).
  Лежит в ``core/templates/product_brief_rules.md``.

Единой точки сборки итогового ответа в пайплайне нет (агент → синтезатор → критик →
переписывание → блок сегментов), поэтому оба текста читаются здесь, без состояния
запроса, и подставляются в каждом месте рендеринга промпта.

Отключается флагами окружения ``COMPANY_CONTEXT_DISABLED`` и ``PRODUCT_RULES_DISABLED``
(как и остальные флаги — читаются на месте, без правки ``config.py``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from . import prompts
from .config import env_bool

logger = logging.getLogger("core.company")

# Переопределение профиля пользователем: python/data/company_profile.md
# (та же конвенция пути, что у Config.data_dir).
_OVERRIDE_PATH = Path(__file__).resolve().parent.parent / "data" / "company_profile.md"

_profile_cache: Optional[str] = None
_rules_cache: Optional[str] = None


def profile_text() -> str:
    """Профиль заказчика отчёта; пустая строка, если контекст выключен флагом."""
    global _profile_cache
    if env_bool("COMPANY_CONTEXT_DISABLED"):
        return ""
    if _profile_cache is None:
        _profile_cache = _load_profile()
    return _profile_cache


def product_rules() -> str:
    """Правила продуктового отчёта; пустая строка, если правила выключены флагом."""
    global _rules_cache
    if env_bool("PRODUCT_RULES_DISABLED"):
        return ""
    if _rules_cache is None:
        _rules_cache = prompts.text("product_brief_rules.md")
    return _rules_cache


def reset_cache() -> None:
    """Сбросить кеш (нужно, если профиль правили во время работы приложения)."""
    global _profile_cache, _rules_cache
    _profile_cache = None
    _rules_cache = None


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
