"""Research pipeline — port of internal/service/query.go (queryService.Process).

The control loop:
    memory context -> RAG-ретрив по локальным документам -> ответ мультиагентами
    -> судья достаточности -> при нехватке: query expansion + domain-restricted
    cached search (+fallbacks) по пробелам от судьи -> пересборка ответа
    -> optional critic/reflection loop -> async-style memory write.

Если локальных документов нет (корпус пуст, RAG выключен или ретрив ничего не
нашёл), пайплайн работает как раньше: сразу веб-поиск по исходному вопросу.

A ``trace`` callback lets the CLI print intermediate steps in verbose mode.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, List, Optional

from search.base import SearchRequest, SearchResult

from . import company, prompts
from .agents.base import AgentRequest
from .cache import TTLCache
from .config import env_bool
from .judge import JudgeResult
from .planner import STATIC_PLAN, QueryPlan
from .segments import (
    SEGMENT_DOCS,
    SEGMENT_HR,
    SEGMENT_OSS,
    SEGMENT_SOURCES_CAP,
    WEB_MERGE_SEGMENTS,
    group_sources_by_segment,
    segment_title,
)
from .models import (
    ErrNoResults,
    ErrNoSources,
    QueryRequest,
    QueryResponse,
    Source,
    SourceRef,
    TrustLevel,
    UsageMetrics,
    extract_domain,
)

logger = logging.getLogger("core.pipeline")

Trace = Callable[[str, str], None]


def _noop_trace(stage: str, detail: str) -> None:
    pass


@dataclass
class PipelineConfig:
    max_search_queries: int = 3
    max_results_per_query: int = 5
    cache_ttl_sec: float = 3600.0
    search_timeout_sec: float = 30.0
    # RAG: минимум попаданий, при котором вообще имеет смысл звать агентов и судью
    rag_min_hits: int = 2
    # ниже этой уверенности судьи идём в веб, даже если он сказал «достаточно»
    rag_judge_min_confidence: float = 0.6
    # сколько пробелов судьи реально уходит в веб (0 — без своего лимита,
    # тогда действует max_queries стратегии, как было раньше)
    rag_max_gaps: int = 2


class ResearchPipeline:
    def __init__(
        self,
        sources,                    # SourceStore
        llm_client,
        search_client,
        cache: TTLCache,
        config: PipelineConfig,
        critic=None,
        critic_config=None,
        world_model=None,
        coordinator=None,
        counting_llm=None,          # for the verbose LLM-request tally
        counting_search=None,       # то же для запросов к поисковому провайдеру
        retriever=None,             # rag.retriever.DocRetriever
        judge=None,                 # core.judge.JudgeService
        planner=None,               # core.planner.PlanService
    ) -> None:
        self._sources = sources
        self._llm = llm_client
        self._search = search_client
        self._cache = cache
        self._config = config
        self._critic = critic
        self._critic_config = critic_config
        self._world_model = world_model
        self._coordinator = coordinator
        self._counting_llm = counting_llm
        self._counting_search = counting_search
        self._retriever = retriever
        self._judge = judge
        self._planner = planner

    # --------------------------------------------------------------------- #
    # Entry point
    # --------------------------------------------------------------------- #

    def process(self, req: QueryRequest, trace: Optional[Trace] = None) -> QueryResponse:
        trace = trace or _noop_trace
        calls_before = self._counting_llm.calls if self._counting_llm else 0
        searches_before = self._counting_search.calls if self._counting_search else 0

        req.validate()
        req.sanitize()

        # 1. world model context
        world_context = ""
        wm_disabled = env_bool("WORLD_MODEL_DISABLED") or env_bool("EVAL_DISABLE_WORLD_MODEL")
        if self._world_model is not None and not wm_disabled:
            try:
                world_context = self._world_model.get_relevant_context(req.user_id, req.text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("world model context failed: %s", exc)
            if world_context:
                trace("memory", f"injected {len(world_context)} chars of prior-research context")

        # sources -> domains + trust map
        user_sources = self._sources.list()

        # 2. локальные документы: ретрив по векторной БД ДО любого обращения к вебу
        doc_results = self._retrieve_docs(req.text, trace)

        # источники нужны для веба; чисто-документный режим их не требует
        if not user_sources and not doc_results:
            raise ErrNoSources

        domains: List[str] = []
        trust_map = {}
        for src in user_sources:
            d = src.domain()
            if d:
                domains.append(d)
                trust_map[d] = src.trust_level
        if env_bool("SEARCH_DOMAIN_FILTER_DISABLED"):
            domains = []

        max_queries = req.strategy.max_queries if req.strategy.max_queries > 0 else 3
        max_results = req.strategy.max_results if req.strategy.max_results > 0 else 15

        # сегменты берутся из размеченных источников (rf/it/consulting); флаг по умолчанию on
        seg_map = {}
        if env_bool("SEGMENTS_ENABLED", True):
            seg_map = group_sources_by_segment(user_sources)

        # 0. план запроса: какие сегменты искать, кто анализирует, какой формы отчёт.
        # Строится один раз и дальше протаскивается по конвейеру.
        plan = self._build_plan(req.text, seg_map, world_context, trace)
        seg_map = _plan_seg_map(seg_map, plan, trace)

        if doc_results:
            # 3. ответ по документам — те же мультиагенты, что и по вебу
            results = doc_results
            answer = self._generate_answer(req.text, results, world_context, req.strategy,
                                           plan, trace)

            # 3.5 судья: хватает ли внутренних документов
            verdict = self._judge_docs(req.text, answer, doc_results, trace)
            min_conf = self._config.rag_judge_min_confidence
            go_web = verdict is not None and verdict.needs_web(min_conf)

            # 3.6 дополнение из интернета по пробелам, названным судьёй
            if go_web and env_bool("RAG_WEB_FALLBACK_DISABLED"):
                trace("rag", "веб-дополнение отключено (RAG_WEB_FALLBACK_DISABLED=1)")
            elif go_web and not user_sources:
                trace("rag", "веб-дополнение пропущено: нет доверенных источников")
            elif go_web:
                web_results = self._web_supplement(
                    verdict.gaps, req.text, seg_map, domains,
                    max_queries, max_results, trace,
                )
                if web_results:
                    results = doc_results + web_results
                    answer = self._generate_answer(
                        req.text, results, world_context, req.strategy, plan, trace
                    )
                    trace("rag", f"итог: {len(doc_results)} локальных + "
                                 f"{len(web_results)} веб-источников")
                else:
                    trace("rag", f"итог: {len(doc_results)} локальных, "
                                 f"интернет ничего не добавил")
            else:
                trace("rag", f"итог: {len(doc_results)} локальных источников, "
                             f"интернет не понадобился")
        else:
            # 2-3. веб-путь по исходному вопросу (поведение до появления RAG)
            results = self._web_search(req.text, seg_map, domains, max_queries,
                                       max_results, trace)
            if not results:
                results = _fallback_source_results(user_sources, max_results)
            if not results:
                raise ErrNoResults
            if seg_map:
                trace("search", f"{len(results)} sources gathered across {len(seg_map)} segments")
            else:
                trace("search", f"{len(results)} sources gathered")

            # 4. answer generation
            answer = self._generate_answer(req.text, results, world_context, req.strategy,
                                           plan, trace)

        # 5. critic / reflection (optional) + структурная сверка ответа с планом
        if self._critic is not None and req.strategy.use_critic:
            answer, results = self._review_with_critic(
                answer, results, req.text, domains, world_context, req.strategy, plan, trace
            )
        else:
            # у quick/standard критика нет (use_critic только у deep), поэтому
            # расхождение с планом можно лишь показать — переписывать некому
            for issue in _structural_issues(answer, plan):
                trace("plan", f"расхождение с планом (не исправлено): {issue}")

        # 5.5 блок «Разбивка по сегментам» (сегменты источников + псевдосегмент документов)
        report_seg_map = self._report_seg_map(seg_map, results)
        if report_seg_map:
            block = self._segment_report(req.text, results, report_seg_map, plan, trace)
            if block:
                answer = f"{answer}\n\n{block}"

        response = QueryResponse(
            text=answer,
            sources=self._to_source_refs(results, trust_map),
            usage=UsageMetrics(
                llm_requests=(self._counting_llm.calls - calls_before) if self._counting_llm else 0,
                search_requests=((self._counting_search.calls - searches_before)
                                 if self._counting_search else 0),
            ),
        )

        # 6. memory write (background thread, like Go's `go func()`)
        if self._world_model is not None and not wm_disabled:
            self._store_memory_async(req.user_id, answer, results, req.text, req.strategy)

        return response

    # --------------------------------------------------------------------- #
    # План запроса (шаг 0)
    # --------------------------------------------------------------------- #

    def _build_plan(self, question: str, seg_map: dict, world_context: str,
                    trace: Trace) -> QueryPlan:
        """План запроса; при любой неудаче — ``STATIC_PLAN``, то есть прежнее поведение."""
        if self._planner is None or env_bool("PLANNER_DISABLED"):
            trace("plan", "планировщик выключен — все сегменты, отбор агентов по "
                          "ключевым словам, полный продуктовый бриф")
            return STATIC_PLAN
        try:
            plan = self._planner.build(question, seg_map, world_context)
        except Exception as exc:  # noqa: BLE001
            logger.warning("планировщик упал: %s", exc)
            trace("plan", f"ошибка планировщика ({exc}) — работаем по-старому")
            return STATIC_PLAN
        for line in plan.describe():
            trace("plan", line)
        return plan

    # --------------------------------------------------------------------- #
    # RAG: ретрив по локальным документам, судья, дополнение из интернета
    # --------------------------------------------------------------------- #

    def _retrieve_docs(self, question: str, trace: Trace) -> List[SearchResult]:
        """Поднять релевантные чанки из векторной БД.

        Возвращает пустой список во всех случаях, когда RAG работать не должен —
        тогда пайплайн уходит в обычный веб-поиск по исходному вопросу.
        """
        if self._retriever is None:
            return []
        if env_bool("RAG_DISABLED"):
            trace("rag", "пропуск: RAG_DISABLED=1")
            return []

        total = self._retriever.count()
        if total == 0:
            trace("rag", "пропуск: корпус пуст — выполните `python -m ingest`")
            return []

        min_score = getattr(self._retriever, "min_score", 0.0)
        results = self._retriever.retrieve(question)
        if not results:
            trace("rag", f"корпус: {total} чанк(ов); попаданий 0 "
                         f"(отсечка {min_score:.2f}) — сразу в веб")
            return []

        scores = [r.score for r in results]
        trace("rag", f"корпус: {total} чанк(ов); после отсечки {min_score:.2f} — "
                     f"{len(results)} (скоры {max(scores):.2f}…{min(scores):.2f})")
        for i, r in enumerate(results, start=1):
            trace("rag", f"  [S{i}] {r.title} — {r.score:.2f}")

        min_hits = self._config.rag_min_hits
        if len(results) < min_hits:
            trace("rag", f"попаданий {len(results)} < RAG_MIN_HITS={min_hits} — "
                         f"сразу в веб, судью не зовём")
            return []
        return results

    def _judge_docs(self, question: str, answer: str, doc_results: List[SearchResult],
                    trace: Trace) -> Optional[JudgeResult]:
        """Вердикт судьи о достаточности документов.

        ``None`` — судья не работал (выключен или не настроен), веб не трогаем.
        """
        if self._judge is None:
            trace("judge", "пропуск: судья не настроен")
            return None
        if env_bool("RAG_JUDGE_DISABLED"):
            trace("judge", "пропуск: RAG_JUDGE_DISABLED=1")
            return None

        try:
            verdict = self._judge.review(question, answer, doc_results)
        except Exception as exc:  # noqa: BLE001
            logger.warning("судья упал: %s", exc)
            trace("judge", f"ошибка судьи ({exc}) — идём в веб")
            return JudgeResult(sufficient=False, confidence=0.0, reason=str(exc))

        min_conf = self._config.rag_judge_min_confidence
        decision = "идём в веб" if verdict.needs_web(min_conf) else "документов достаточно"
        trace("judge", f"sufficient={str(verdict.sufficient).lower()} "
                       f"confidence={verdict.confidence:.2f} (порог {min_conf:.2f}) — {decision}")
        if verdict.reason:
            trace("judge", f"причина: {verdict.reason}")
        return verdict

    def _web_supplement(self, gaps: List[str], question: str, seg_map: dict,
                        domains: List[str], max_queries: int, max_results: int,
                        trace: Trace) -> List[SearchResult]:
        """Догрузить веб-источники по пробелам, названным судьёй.

        Каждый пробел идёт в тот же веб-поиск, что и обычный вопрос: сегментное
        расширение -> доверенные домены -> откат в открытый веб.
        """
        # у пробелов свой лимит: каждый стоит полного сегментного поиска
        # (сегменты x запросы x откаты), поэтому max_queries здесь умножался бы
        # на себя. 0 — вернуться к прежнему поведению.
        gap_limit = self._config.rag_max_gaps
        if gap_limit <= 0:
            gap_limit = max_queries
        queries = _normalize_critic_queries(gaps, gap_limit)
        if len(gaps) > len(queries):
            trace("judge", f"пробелов {len(gaps)}, берём {len(queries)} "
                           f"(RAG_MAX_GAPS={gap_limit})")
        if not queries:
            trace("judge", "пробелы не сформулированы — ищем по исходному вопросу")
            queries = [question]

        merged: List[SearchResult] = []
        for i, gap in enumerate(queries, start=1):
            trace("judge", f"пробел {i}: {gap}")
            # expand=False: пробел судьи — уже готовый самостоятельный поисковый
            # запрос (этого прямо требует judge_system.md). Повторное расширение
            # размывало его вокруг компаний сегмента: технический пробел
            # превращался в «зарплата AI-инженер 2026» для hr и в «Сбер новости»
            # для rf, то есть в чистое сжигание кредитов.
            found = self._web_search(gap, seg_map, domains, max_queries, max_results,
                                     trace, label=f"[по пробелу {i}]", expand=False)
            if found:
                merged, _ = _merge_search_results(merged, found, max_results)
        return merged

    def _web_search(self, question: str, seg_map: dict, domains: List[str],
                    max_queries: int, max_results: int, trace: Trace,
                    label: str = "", expand: bool = True) -> List[SearchResult]:
        """Веб-поиск по одному вопросу: сегментный путь или плоский, с откатами.

        ``expand=False`` — искать ровно по переданной строке, без LLM-расширения
        (используется для пробелов судьи: они уже сформулированы как запросы).
        """
        pfx = f"{label} " if label else ""
        if seg_map:
            results = self._segmented_search(question, seg_map, max_queries,
                                             max_results, trace, label, expand)
            if not results:
                trace("search", f"{pfx}сегментный поиск пуст, повтор по вопросу в открытом вебе")
                results = self._search_with_cache([question], [], max_results)
            return results

        # плоский путь (сегменты выключены или источники не размечены)
        search_queries = [question]
        if expand and not env_bool("QUERY_EXPANSION_DISABLED") and not env_bool("EVAL_DISABLE_QUERY_EXPANSION"):
            try:
                search_queries = self._expand_query(question, max_queries)
            except Exception as exc:  # noqa: BLE001
                logger.warning("query expansion failed, using original: %s", exc)
                search_queries = [question]
        trace("expand", f"{pfx}{len(search_queries)} search queries: {search_queries}")

        results = self._search_with_cache(search_queries, domains, max_results)
        if not results and domains:
            trace("search", f"{pfx}domain-restricted search empty, retrying without domain filter")
            results = self._search_with_cache(search_queries, [], max_results)
        if not results:
            trace("search", f"{pfx}expanded search empty, retrying original question")
            results = self._search_with_cache([question], [], max_results)
        return results

    @staticmethod
    def _report_seg_map(seg_map: dict, results: List[SearchResult]) -> dict:
        """Сегменты для блока отчёта: документы идут первым псевдосегментом.

        В сам поиск этот словарь не попадает — `docs` нечего искать в вебе.
        """
        has_docs = any(r.segment == SEGMENT_DOCS for r in results)
        if not has_docs:
            return dict(seg_map)
        return {SEGMENT_DOCS: {"companies": [], "domains": []}, **seg_map}

    # --------------------------------------------------------------------- #
    # Answer generation
    # --------------------------------------------------------------------- #

    def _generate_answer(self, question: str, results: List[SearchResult],
                         world_context: str, strategy, plan: QueryPlan,
                         trace: Trace) -> str:
        brief = company.brief_rules(plan)
        if self._coordinator is not None and not env_bool("AGENT_COORDINATOR_DISABLED"):
            try:
                coord_resp = self._coordinator.process(
                    AgentRequest(
                        question=question,
                        search_results=results,
                        context=world_context,
                        strategy=strategy,
                        brief_rules=brief,
                        agents=list(plan.agents),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("coordinator processing failed, falling back to analyze: %s", exc)
            else:
                if coord_resp is not None and coord_resp.final_answer:
                    trace("agents", f"used {len(coord_resp.agents_used)} agents: {coord_resp.agents_used}")
                    return coord_resp.final_answer
        trace("analyze", "single-shot analysis")
        return self._analyze(question, results, world_context, brief)

    def _analyze(self, user_query: str, results: List[SearchResult],
                 world_context: str = "", brief_rules: str = "") -> str:
        user_prompt = prompts.render(
            "analysis_user.tmpl",
            {
                "Sources": _prompt_sources(results, 2000),
                "UserQuery": user_query,
                "Company": company.profile_text(),
                "Context": world_context,
            },
        )
        system_prompt = prompts.render(
            "analysis_system.md", {"ProductRules": brief_rules}
        )
        return self._llm.complete_with_system(system_prompt, user_prompt)

    # --------------------------------------------------------------------- #
    # Query expansion
    # --------------------------------------------------------------------- #

    def _expand_query(self, user_query: str, max_queries: int,
                      companies: Optional[List[str]] = None,
                      segment: str = "", focus: str = "") -> List[str]:
        from datetime import datetime
        current_year = datetime.now().year
        system_prompt = prompts.render(
            "query_expansion_system.tmpl",
            {
                "MaxQueries": max_queries,
                "CurrentYear": current_year,
                # список компаний сегмента вплетается в запросы (пусто в плоском режиме)
                "Companies": ", ".join(companies) if companies else "",
                # сегмент рынка труда ищет вилки окладов и численность, а не новости
                "SalaryFocus": segment == SEGMENT_HR and bool(companies),
                # сегмент открытого кода ищет сами репозитории, а не новости о хостингах
                "RepoFocus": segment == SEGMENT_OSS and bool(companies),
                # что именно искать в этом сегменте по этому вопросу (из плана)
                "Focus": focus,
            },
        )
        user_prompt = prompts.render("query_expansion_user.tmpl", {"UserQuery": user_query})
        response = self._llm.complete_with_system(system_prompt, user_prompt)
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            return [user_query]
        queries = data.get("queries") or []
        if not queries:
            return [user_query]
        return queries[:max_queries]

    # --------------------------------------------------------------------- #
    # Segmented search + segment report block
    # --------------------------------------------------------------------- #

    def _segmented_search(self, user_query: str, seg_map: dict, max_queries: int,
                          max_results: int, trace: Trace,
                          label: str = "", expand: bool = True) -> List[SearchResult]:
        """Поиск по каждому сегменту: доверенные домены сегмента, при пустом
        результате — откат в открытый веб (с названиями компаний в запросах).

        Каждому результату проставляется провенанс ``segment``. Возвращает единый
        список источников (дедуп по URL, сегменты в порядке ``seg_map``; первый
        нашедший сегмент побеждает при совпадении URL).
        """
        pfx = f"{label} " if label else ""
        expansion_disabled = (not expand
                              or env_bool("QUERY_EXPANSION_DISABLED")
                              or env_bool("EVAL_DISABLE_QUERY_EXPANSION"))
        seg_results: dict = {}
        for seg, info in seg_map.items():
            companies = info.get("companies", [])
            seg_domains = info.get("domains", [])
            focus = info.get("focus", "")
            if expansion_disabled:
                queries = [user_query]
            else:
                try:
                    queries = self._expand_query(user_query, max_queries, companies,
                                                 seg, focus)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("segment %s query expansion failed: %s", seg, exc)
                    queries = [user_query]
            trace("expand", f"{pfx}[{seg}] {len(queries)} queries: {queries}")

            results: List[SearchResult] = []
            if seg_domains:
                results = self._search_with_cache(queries, seg_domains, max_results)

            if seg in WEB_MERGE_SEGMENTS:
                # сегмент про компании: новости живут по всему вебу — всегда домешиваем
                # открытый веб (домены дают цифры/факты, веб — новости) и объединяем.
                # для hr по той же причине: зарплатные обзоры размазаны по вебу
                web = self._search_with_cache(queries, [], max_results)
                if web:
                    results, _ = _merge_search_results(results, web, max_results)
                what = "зарплаты" if seg == SEGMENT_HR else "новости"
                trace("search", f"{pfx}[{seg}] доверенные домены + открытый веб ({what}): {len(results)}")
            elif not results:
                # доменный сегмент: открытый веб только когда доверенные домены пусты
                trace("search", f"{pfx}[{seg}] по доверенным доменам пусто, откат в открытый веб")
                results = self._search_with_cache(queries, [], max_results)

            results = results[:SEGMENT_SOURCES_CAP]
            for r in results:
                r.segment = seg
            trace("search", f"{pfx}[{seg}] {len(results)} sources")
            seg_results[seg] = results

        seen = set()
        merged: List[SearchResult] = []
        for seg in seg_map:
            for r in seg_results.get(seg, []):
                if r.url in seen:
                    continue
                seen.add(r.url)
                merged.append(r)
        return merged

    def _segment_report(self, question: str, results: List[SearchResult], seg_map: dict,
                        plan: QueryPlan, trace: Trace) -> str:
        """Сгенерировать блок «Разбивка по сегментам» из размеченных источников.

        Использует те же сквозные индексы [S#], что и итоговый список источников
        (порядок ``results``), поэтому ссылки в блоке совпадают со списком.
        """
        by_seg: dict = {}
        for i, r in enumerate(results):
            if not r.segment:
                continue
            content = r.content
            if len(content) > 1500:
                content = content[:1500] + "..."
            by_seg.setdefault(r.segment, []).append(
                {"Index": i + 1, "Title": r.title, "URL": r.url, "Content": content}
            )

        segments = []
        for seg in seg_map:
            srcs = by_seg.get(seg)
            if not srcs:
                continue
            segments.append({"Key": seg, "Title": segment_title(seg), "Sources": srcs})
        if not segments:
            return ""

        try:
            # блок сегментов даёт только фактуру и ссылки; какие таблицы в нём
            # уместны и какие разделы не надо дублировать — решает план запроса
            sys_prompt = prompts.render("segment_report_system.tmpl", {
                "SalaryTable": plan.need("salary_bands"),
                "RepoTable": plan.need("repos"),
                "Sections": "; ".join(plan.section_titles()),
            })
            user_prompt = prompts.render(
                "segment_report_user.tmpl",
                {
                    "Question": question,
                    "Segments": segments,
                    "Company": company.profile_text(),
                },
            )
            block = self._llm.complete_with_system(sys_prompt, user_prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("segment report generation failed: %s", exc)
            return ""
        trace("segments", f"segment block for {len(segments)} segments")
        return block.strip()

    # --------------------------------------------------------------------- #
    # Search + cache
    # --------------------------------------------------------------------- #

    def _search_with_cache(self, queries: List[str], domains: List[str],
                           max_results: int) -> List[SearchResult]:
        def run(query: str) -> List[SearchResult]:
            try:
                return self._search_single_query(query, domains, max_results)
            except Exception as exc:  # noqa: BLE001
                logger.warning("search query failed %r: %s", query, exc)
                return []

        collected: List[List[SearchResult]] = []
        if queries:
            with ThreadPoolExecutor(max_workers=max(1, len(queries))) as pool:
                futures = [pool.submit(run, q) for q in queries]
                for fut in futures:
                    try:
                        collected.append(fut.result(timeout=self._config.search_timeout_sec))
                    except Exception as exc:  # noqa: BLE001 - timeout or error → skip
                        logger.warning("search future failed: %s", exc)

        seen = set()
        all_results: List[SearchResult] = []
        for results in collected:
            for r in results:
                if r.url not in seen:
                    seen.add(r.url)
                    all_results.append(r)

        all_results.sort(key=lambda r: r.score, reverse=True)
        if len(all_results) > max_results:
            all_results = all_results[:max_results]
        return all_results

    def _search_single_query(self, query: str, domains: List[str],
                             max_results: int) -> List[SearchResult]:
        key = self._cache_key(query, domains)
        cached, ok = self._cache.get(key)
        if ok:
            return cached

        resp = self._search.search(
            SearchRequest(
                query=query,
                include_domains=domains,
                max_results=max_results,
                search_depth="basic",
            )
        )
        self._cache.set(key, resp.results, self._config.cache_ttl_sec)
        return resp.results

    def _cache_key(self, query: str, domains: List[str]) -> str:
        normalized = _normalize_query(query)
        data = normalized + ",".join(sorted(domains))
        digest = hashlib.sha256(data.encode("utf-8")).hexdigest()
        return f"search:{digest[:16]}"

    # --------------------------------------------------------------------- #
    # Critic loop (reflection) — port of reviewWithCritic
    # --------------------------------------------------------------------- #

    def _review_with_critic(self, answer: str, sources: List[SearchResult], question: str,
                            domains: List[str], world_context: str, strategy,
                            plan: QueryPlan, trace: Trace) -> tuple:
        current_answer = answer
        current_sources = sources
        max_retries = self._critic_config.max_retries
        strict = self._critic_config.strict_mode

        brief = company.brief_rules(plan)
        for attempt in range(max_retries + 1):
            try:
                result = self._critic.review(current_answer, current_sources, question,
                                             brief, plan.is_product())
            except Exception as exc:  # noqa: BLE001
                logger.warning("critic review failed, returning current answer: %s", exc)
                return current_answer, current_sources

            # уровень 3 принуждения: заголовки ответа сверяются с планом кодом,
            # а расхождения уходят критику как обычные замечания — переписывать
            # ответ он уже умеет
            structural = _structural_issues(current_answer, plan)
            if structural:
                result.issues = list(result.issues) + structural
                result.approved = False
                for issue in structural:
                    trace("plan", f"расхождение с планом: {issue}")

            trace(
                "critic",
                f"attempt {attempt}: approved={result.approved} issues={len(result.issues)} "
                f"needs_search={result.needs_search}",
            )

            needs_revision = result.needs_revision_strict(strict)

            if result.needs_search:
                if attempt >= max_retries:
                    return current_answer, current_sources
                updated_sources, ok = self._search_for_critic(
                    result.search_queries, current_sources, domains, strategy
                )
                if ok:
                    try:
                        current_answer = self._generate_answer(
                            question, updated_sources, world_context, strategy, plan, trace
                        )
                        current_sources = updated_sources
                        continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("failed to regenerate after verifier search: %s", exc)
                        if not needs_revision:
                            return current_answer, current_sources
                elif not needs_revision:
                    return current_answer, current_sources

            if not result.needs_revision_strict(strict):
                return current_answer, current_sources

            if attempt >= max_retries:
                return current_answer, current_sources

            try:
                current_answer = self._improve_answer(current_answer, result,
                                                      current_sources, question, brief)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to improve answer, returning current: %s", exc)
                return current_answer, current_sources

        return current_answer, current_sources

    def _search_for_critic(self, queries: List[str], current_sources: List[SearchResult],
                           domains: List[str], strategy) -> tuple:
        max_queries = strategy.max_queries if strategy.max_queries > 0 else self._config.max_search_queries
        if max_queries <= 0:
            max_queries = 3
        search_queries = _normalize_critic_queries(queries, max_queries)
        if not search_queries:
            logger.warning("verifier requested search without valid queries")
            return current_sources, False

        max_results = strategy.max_results if strategy.max_results > 0 else 15
        results = self._search_with_cache(search_queries, domains, max_results)
        if not results:
            return current_sources, False

        merged, has_new = _merge_search_results(current_sources, results, max_results)
        if not has_new:
            return current_sources, False
        return merged, True

    def _improve_answer(self, current_answer: str, critic_result, sources: List[SearchResult],
                        question: str, brief_rules: str = "") -> str:
        issues = [{"Index": i + 1, "Text": t} for i, t in enumerate(critic_result.issues)]
        suggestions = critic_result.suggestions[:3]
        user_prompt = prompts.render(
            "answer_improvement_user.tmpl",
            {
                "Issues": issues,
                "Suggestions": suggestions,
                "CurrentAnswer": current_answer,
                "Sources": _prompt_sources(sources, 1500),
                "Question": question,
                "Company": company.profile_text(),
            },
        )
        system_prompt = prompts.render(
            "answer_improvement_system.md", {"ProductRules": brief_rules}
        )
        return self._llm.complete_with_system(system_prompt, user_prompt)

    # --------------------------------------------------------------------- #
    # Result shaping / memory
    # --------------------------------------------------------------------- #

    def _to_source_refs(self, results: List[SearchResult], trust_map: dict) -> List[SourceRef]:
        refs = []
        for i, r in enumerate(results):
            # чанки собственных документов доверяем безусловно: доменного ключа
            # у doc://… нет, а trust_map строится только по веб-источникам
            if r.segment == SEGMENT_DOCS:
                trust = TrustLevel.HIGH
            else:
                trust = trust_map.get(extract_domain(r.url), TrustLevel.MEDIUM)
            refs.append(
                SourceRef(
                    marker=f"[S{i + 1}]",
                    title=r.title,
                    url=r.url,
                    content=r.content,
                    trust_level=trust,
                    segment=r.segment,
                )
            )
        return refs

    def _store_memory_async(self, user_id: int, answer: str, results: List[SearchResult],
                            question: str, strategy) -> None:
        def work() -> None:
            try:
                self._world_model.extract_and_store(user_id, answer, results, question, strategy)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to save to world model: %s", exc)

        threading.Thread(target=work, daemon=True).start()


# --------------------------------------------------------------------------- #
# Free functions (ports of query.go helpers)
# --------------------------------------------------------------------------- #

def _normalize_query(q: str) -> str:
    return " ".join(q.lower().strip().split())


def _plan_seg_map(seg_map: dict, plan: QueryPlan, trace: Trace) -> dict:
    """Сузить сегменты до тех, что назвал план, и подставить его компании и фокус.

    Пустой список сегментов в плане — все сегменты (прежнее поведение): сузить набор
    до нуля хуже, чем не сужать вовсе. Порядок берётся из плана, а значит он же
    задаёт порядок сквозных номеров [S#] в отчёте.
    """
    if not seg_map or not plan.segments:
        return seg_map
    out: dict = {}
    for sp in plan.segments:
        info = seg_map.get(sp.key)
        if info is None:
            continue
        out[sp.key] = {
            # компании из плана — вместо случайной выборки round-robin по всему
            # списку сегмента (в consulting их 35, в запросы попадали первые пять)
            "companies": sp.companies or info.get("companies", []),
            "domains": info.get("domains", []),
            "focus": sp.focus,
        }
    if not out:
        return seg_map
    dropped = [k for k in seg_map if k not in out]
    if dropped:
        trace("plan", f"сегменты по плану: {', '.join(out)}; "
                      f"пропущены: {', '.join(dropped)}")
    return out


# Заголовки разделов ответа: ровно «## », без «### » (подразделы плану не подчиняются).
_SECTION_HEADING = re.compile(r"^##[ \t]+([^#\n].*?)[ \t]*$", re.MULTILINE)


def _normalize_heading(title: str) -> str:
    """Нормализация для нечёткого сравнения заголовка с разделом плана."""
    cleaned = re.sub(r"[^0-9a-zа-яё ]+", " ", title.lower().replace("ё", "е"))
    return " ".join(cleaned.split())


def _headings_match(a: str, b: str) -> bool:
    """«Метрики качества» и «Метрики качества и как их мерить» — один раздел."""
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _structural_issues(answer: str, plan: QueryPlan) -> List[str]:
    """Сверить заголовки ответа с разделами плана (уровень 3 принуждения).

    Без LLM: заголовки собираются регуляркой, сравнение нечёткое по
    нормализованному тексту. Возвращает замечания для критика.
    """
    planned = plan.section_titles()
    if not planned:
        return []
    found = [h.strip() for h in _SECTION_HEADING.findall(answer)]
    norm_found = {h: _normalize_heading(h) for h in found}
    norm_planned = {t: _normalize_heading(t) for t in planned}

    issues = []
    missing = [t for t, nt in norm_planned.items()
               if not any(_headings_match(nt, nf) for nf in norm_found.values())]
    if missing:
        issues.append("в ответе нет разделов, предусмотренных планом: "
                      + "; ".join(missing) + ". Добавьте их с этими заголовками.")
    extra = [h for h, nh in norm_found.items()
             if not any(_headings_match(nh, nt) for nt in norm_planned.values())]
    if extra:
        issues.append("в ответе есть разделы сверх плана: " + "; ".join(extra)
                      + ". Уберите их или перенесите содержание в разделы плана.")
    return issues


def _prompt_sources(results: List[SearchResult], max_content: int) -> List[dict]:
    items = []
    for i, r in enumerate(results):
        content = r.content
        if max_content > 0 and len(content) > max_content:
            content = content[:max_content] + "..."
        items.append(
            {"Index": i + 1, "Title": r.title, "URL": r.url, "Score": r.score, "Content": content}
        )
    return items


def _fallback_source_results(sources: List[Source], max_results: int) -> List[SearchResult]:
    if max_results <= 0 or max_results > len(sources):
        max_results = len(sources)
    results = []
    for i in range(max_results):
        src = sources[i]
        content = f"{src.name} {src.url}".strip()
        results.append(SearchResult(title=src.name, url=src.url, content=content, score=0.01))
    return results


def _normalize_critic_queries(queries: List[str], max_queries: int) -> List[str]:
    seen = set()
    result = []
    for query in queries:
        query = query.strip()
        if not query:
            continue
        key = " ".join(query.lower().split())
        if key in seen:
            continue
        seen.add(key)
        result.append(query)
        if max_queries > 0 and len(result) >= max_queries:
            break
    return result


def _merge_search_results(existing: List[SearchResult], extra: List[SearchResult],
                          max_results: int) -> tuple:
    by_url = {}
    existing_urls = set()
    for item in existing:
        by_url[item.url] = item
        existing_urls.add(item.url)
    for item in extra:
        current = by_url.get(item.url)
        if current is not None:
            if item.score > current.score:
                by_url[item.url] = item
            continue
        by_url[item.url] = item

    merged = list(by_url.values())
    merged.sort(key=lambda r: (-r.score, r.url))
    if max_results > 0 and len(merged) > max_results:
        merged = merged[:max_results]

    for item in merged:
        if item.url not in existing_urls:
            return merged, True
    return merged, False
