"""Сегменты источников — группировка доверенных сайтов по бизнес-сегментам.

Сегменты размечены в данных (`data/sources.json`, поле ``segment`` у каждого источника):

    rf         — российский рынок: банки, финтех, экосистемы, Мосбиржа
    it         — мировые ИТ-гиганты
    consulting — консалтинговые и аналитические фирмы
    hr         — рынок труда и оплата труда: вилки окладов, грейды, численность

Этот модуль выводит список сегментов из самих источников и даёт им русские
заголовки для итогового отчёта. Пайплайн использует группировку, чтобы искать по
каждому сегменту отдельно (названия компаний вплетаются в поисковые запросы) и
собирать блок «Разбивка по сегментам».
"""

from __future__ import annotations

from typing import Dict, List

from .models import Source

# Сегмент рынка труда: его источники — не компании-ньюсмейкеры, а площадки с
# зарплатной статистикой, поэтому расширение запросов для него идёт по другому
# сценарию (вилки окладов и численность вместо новостей).
SEGMENT_HR = "hr"

# Русские заголовки известных сегментов для блока отчёта.
SEGMENT_TITLES: Dict[str, str] = {
    "rf": "Российский рынок (банки, финтех, экосистемы)",
    "it": "Мировые ИТ-гиганты",
    "consulting": "Консалтинг и аналитика",
    "hr": "Рынок труда и оплата труда",
}

# Порядок вывода сегментов в отчёте (известные — в этом порядке, прочие — следом).
SEGMENT_ORDER: List[str] = ["rf", "it", "consulting", "hr"]

# Сколько источников максимум оставлять на сегмент (для основного ответа и блока).
SEGMENT_SOURCES_CAP = 8

# Сегменты про конкретные компании: новости о них размазаны по всему вебу, поэтому
# к доменному поиску ВСЕГДА домешивается открытый веб (домены дают цифры/факты,
# веб — новости: назначения, сделки, инвестиции, новые направления). Прочие сегменты
# (например, consulting) остаются на доверенных доменах с откатом в веб только при пустоте.
# hr здесь по той же причине: зарплатные обзоры и вилки размазаны по вебу (агрегаторы,
# отраслевые обзоры, статьи), одних доверенных доменов для ссылок на оклады мало.
WEB_MERGE_SEGMENTS = {"rf", "it", "hr"}


def segment_title(key: str) -> str:
    """Русский заголовок сегмента; для неизвестного ключа — сам ключ."""
    return SEGMENT_TITLES.get(key, key)


def segment_order(sources: List[Source]) -> List[str]:
    """Список сегментов, реально присутствующих в источниках, в фиксированном порядке.

    Известные сегменты идут в порядке SEGMENT_ORDER, неизвестные — следом, в порядке
    первого появления. Источники с пустым ``segment`` игнорируются.
    """
    present = {s.segment for s in sources if s.segment}
    ordered = [k for k in SEGMENT_ORDER if k in present]
    for s in sources:
        if s.segment and s.segment not in ordered:
            ordered.append(s.segment)
    return ordered


def group_sources_by_segment(sources: List[Source]) -> Dict[str, Dict[str, List[str]]]:
    """Сгруппировать источники по сегменту.

    Возвращает ``{seg: {"companies": [name...], "domains": [domain...]}}`` в порядке
    ``segment_order``. Компании берутся из ``Source.name`` (это бренды: Сбербанк, Amazon,
    …), домены — из ``Source.domain()``. Источники без сегмента не попадают в результат.
    """
    result: Dict[str, Dict[str, List[str]]] = {
        seg: {"companies": [], "domains": []} for seg in segment_order(sources)
    }
    for s in sources:
        if not s.segment or s.segment not in result:
            continue
        if s.name and s.name not in result[s.segment]["companies"]:
            result[s.segment]["companies"].append(s.name)
        d = s.domain()
        if d and d not in result[s.segment]["domains"]:
            result[s.segment]["domains"].append(d)
    return result
