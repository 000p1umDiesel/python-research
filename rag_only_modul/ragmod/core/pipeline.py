"""Конвейер исследования по локальным документам — версия core/pipeline.py без веба.

Управляющий цикл:
    план запроса -> контекст из памяти -> ретрив по векторной БД -> ответ
    мультиагентами -> судья достаточности (при нехватке — честная пометка, идти
    некуда) -> опциональный цикл критика/рефлексии -> фоновая запись в память.

Отличия от оригинала:
  * нет ``sources``/``search_client``/``cache`` — единственный источник знаний
    это корпус в ``docs/``, поэтому пустой ретрив это ``ErrNoDocuments``, а не
    повод уйти в интернет;
  * ``RAG_MIN_HITS`` больше не обнуляет результат (уходить некуда), а взводит
    признак «мало данных», который попадает в ту же пометку, что и вердикт судьи;
  * из цикла критика вырезана ветка ``needs_search``: догрузить нечего, поэтому
    сразу переписываем ответ;
  * у плана запроса нет поля ``segments``: сегментов источников здесь не существует,
    план решает только состав агентов и форму отчёта (см. ``core/planner.py``).

Колбэк ``trace`` печатает промежуточные шаги в режиме /verbose.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from . import company, prompts
from .agents.base import AgentRequest
from .config import env_bool
from .judge import JudgeResult
from .planner import STATIC_PLAN, QueryPlan
from .models import (
    ErrNoDocuments,
    QueryRequest,
    QueryResponse,
    SourceRef,
    TrustLevel,
    UsageMetrics,
)
from .types import DocResult

logger = logging.getLogger("core.pipeline")

Trace = Callable[[str, str], None]

# Заголовок блока о нехватке данных. Вынесен в константу: его же ищет REPL,
# чтобы не дублировать предупреждение.
GAP_NOTICE = "⚠️ Не хватает информации в документах, нужен интернет."


def _noop_trace(stage: str, detail: str) -> None:
    pass


@dataclass
class PipelineConfig:
    # RAG: ниже этого числа попаданий ответ помечается как построенный на скудной выборке
    rag_min_hits: int = 2
    # ниже этой уверенности судьи ответ помечается как неполный,
    # даже если судья сказал «достаточно»
    rag_judge_min_confidence: float = 0.6


class ResearchPipeline:
    def __init__(
        self,
        llm_client,
        config: PipelineConfig,
        retriever,                  # rag.retriever.DocRetriever
        critic=None,
        critic_config=None,
        world_model=None,
        coordinator=None,
        counting_llm=None,          # для подсчёта LLM-запросов в /verbose
        judge=None,                 # core.judge.JudgeService
        planner=None,               # core.planner.PlanService
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._retriever = retriever
        self._critic = critic
        self._critic_config = critic_config
        self._world_model = world_model
        self._coordinator = coordinator
        self._counting_llm = counting_llm
        self._judge = judge
        self._planner = planner

    # --------------------------------------------------------------------- #
    # Entry point
    # --------------------------------------------------------------------- #

    def process(self, req: QueryRequest, trace: Optional[Trace] = None) -> QueryResponse:
        trace = trace or _noop_trace
        calls_before = self._counting_llm.calls if self._counting_llm else 0

        req.validate()
        req.sanitize()

        # 1. контекст из мировой модели
        world_context = ""
        wm_disabled = env_bool("WORLD_MODEL_DISABLED") or env_bool("EVAL_DISABLE_WORLD_MODEL")
        if self._world_model is not None and not wm_disabled:
            try:
                world_context = self._world_model.get_relevant_context(req.user_id, req.text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("не удалось получить контекст памяти: %s", exc)
            if world_context:
                trace("memory", f"подмешано {len(world_context)} символов прошлых исследований")

        # 2. ретрив по локальным документам — единственный источник фактуры
        results, low_recall = self._retrieve_docs(req.text, trace)

        # 3. план запроса: кто анализирует и какой формы ждать отчёт.
        # Строится один раз и дальше протаскивается по конвейеру.
        plan = self._build_plan(req.text, world_context, trace)

        # 4. ответ мультиагентами по поднятым чанкам
        answer = self._generate_answer(req.text, results, world_context, req.strategy,
                                       plan, trace)

        # 5. судья: хватает ли внутренних документов
        verdict = self._judge_docs(req.text, answer, results, trace)
        min_conf = self._config.rag_judge_min_confidence
        insufficient = low_recall or (verdict is not None and verdict.needs_web(min_conf))

        # 6. критик / рефлексия (только для стратегий с use_critic)
        #    + структурная сверка ответа с планом
        if self._critic is not None and req.strategy.use_critic:
            answer = self._review_with_critic(
                answer, results, req.text, req.strategy, plan, trace
            )
        else:
            # у quick/standard критика нет (use_critic только у deep), поэтому
            # расхождение с планом можно лишь показать — переписывать некому
            for issue in _structural_issues(answer, plan):
                trace("plan", f"расхождение с планом (не исправлено): {issue}")

        # 7. пометка о нехватке данных — дописывается последней, чтобы её не
        #    затёр переписанный критиком ответ
        if insufficient:
            answer = f"{answer}\n\n{_gap_block(verdict, low_recall)}"
            trace("judge", "ответ помечен как неполный: данных в корпусе не хватает")

        response = QueryResponse(
            text=answer,
            sources=self._to_source_refs(results),
            usage=UsageMetrics(
                llm_requests=(self._counting_llm.calls - calls_before) if self._counting_llm else 0
            ),
        )

        # 8. запись в память (фоновый поток, как `go func()` в Go)
        if self._world_model is not None and not wm_disabled:
            self._store_memory_async(req.user_id, answer, results, req.text, req.strategy)

        return response

    # --------------------------------------------------------------------- #
    # План запроса
    # --------------------------------------------------------------------- #

    def _build_plan(self, question: str, world_context: str, trace: Trace) -> QueryPlan:
        """План запроса; при любой неудаче — ``STATIC_PLAN``, то есть прежнее поведение."""
        if self._planner is None or env_bool("PLANNER_DISABLED"):
            trace("plan", "планировщик выключен — отбор агентов по ключевым словам, "
                          "полный продуктовый бриф")
            return STATIC_PLAN
        try:
            plan = self._planner.build(question, world_context)
        except Exception as exc:  # noqa: BLE001
            logger.warning("планировщик упал: %s", exc)
            trace("plan", f"ошибка планировщика ({exc}) — работаем по-старому")
            return STATIC_PLAN
        for line in plan.describe():
            trace("plan", line)
        return plan

    # --------------------------------------------------------------------- #
    # RAG: ретрив по локальным документам и судья достаточности
    # --------------------------------------------------------------------- #

    def _retrieve_docs(self, question: str, trace: Trace) -> Tuple[List[DocResult], bool]:
        """Поднять релевантные чанки из векторной БД.

        Возвращает (чанки, признак скудной выборки). Пустой результат — это
        ``ErrNoDocuments``: в отличие от основного проекта, отступать в веб некуда.
        """
        if self._retriever is None:
            raise ErrNoDocuments

        total = self._retriever.count()
        if total == 0:
            trace("rag", "корпус пуст — положите PDF в docs/ и выполните /ingest")
            raise ErrNoDocuments

        min_score = getattr(self._retriever, "min_score", 0.0)
        results = self._retriever.retrieve(question)
        if not results:
            trace("rag", f"корпус: {total} чанк(ов); попаданий 0 "
                         f"(отсечка {min_score:.2f})")
            raise ErrNoDocuments

        scores = [r.score for r in results]
        trace("rag", f"корпус: {total} чанк(ов); после отсечки {min_score:.2f} — "
                     f"{len(results)} (скоры {max(scores):.2f}…{min(scores):.2f})")
        for i, r in enumerate(results, start=1):
            trace("rag", f"  [S{i}] {r.title} — {r.score:.2f}")

        min_hits = self._config.rag_min_hits
        low_recall = len(results) < min_hits
        if low_recall:
            trace("rag", f"попаданий {len(results)} < RAG_MIN_HITS={min_hits} — "
                         f"отвечаем, но помечаем ответ как неполный")
        return results, low_recall

    def _judge_docs(self, question: str, answer: str, doc_results: List[DocResult],
                    trace: Trace) -> Optional[JudgeResult]:
        """Вердикт судьи о достаточности документов.

        ``None`` — судья не работал (выключен или не настроен).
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
            trace("judge", f"ошибка судьи ({exc}) — считаем документы недостаточными")
            return JudgeResult(sufficient=False, confidence=0.0, reason=str(exc))

        min_conf = self._config.rag_judge_min_confidence
        decision = "данных не хватает" if verdict.needs_web(min_conf) else "документов достаточно"
        trace("judge", f"sufficient={str(verdict.sufficient).lower()} "
                       f"confidence={verdict.confidence:.2f} (порог {min_conf:.2f}) — {decision}")
        if verdict.reason:
            trace("judge", f"причина: {verdict.reason}")
        return verdict

    # --------------------------------------------------------------------- #
    # Генерация ответа
    # --------------------------------------------------------------------- #

    def _generate_answer(self, question: str, results: List[DocResult],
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
                logger.warning("координатор упал, откат на single-shot analyze: %s", exc)
            else:
                if coord_resp is not None and coord_resp.final_answer:
                    trace("agents", f"использовано агентов: {len(coord_resp.agents_used)} "
                                    f"— {coord_resp.agents_used}")
                    return coord_resp.final_answer
        trace("analyze", "single-shot analysis")
        return self._analyze(question, results, world_context, brief)

    def _analyze(self, user_query: str, results: List[DocResult],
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
    # Цикл критика (рефлексия) — порт reviewWithCritic без веб-ветки
    # --------------------------------------------------------------------- #

    def _review_with_critic(self, answer: str, sources: List[DocResult], question: str,
                            strategy, plan: QueryPlan, trace: Trace) -> str:
        current_answer = answer
        max_retries = self._critic_config.max_retries
        strict = self._critic_config.strict_mode

        brief = company.brief_rules(plan)
        for attempt in range(max_retries + 1):
            try:
                result = self._critic.review(current_answer, sources, question,
                                             brief, plan.is_product())
            except Exception as exc:  # noqa: BLE001
                logger.warning("критик упал, возвращаем текущий ответ: %s", exc)
                return current_answer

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
                f"итерация {attempt}: approved={result.approved} "
                f"issues={len(result.issues)}",
            )
            # result.needs_search сознательно игнорируется: догружать неоткуда,
            # нехватку данных отдельно отметит судья.

            if not result.needs_revision_strict(strict):
                return current_answer

            if attempt >= max_retries:
                return current_answer

            try:
                current_answer = self._improve_answer(
                    current_answer, result, sources, question, brief
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("не удалось улучшить ответ, возвращаем текущий: %s", exc)
                return current_answer

        return current_answer

    def _improve_answer(self, current_answer: str, critic_result, sources: List[DocResult],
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
    # Сборка ответа / память
    # --------------------------------------------------------------------- #

    @staticmethod
    def _to_source_refs(results: List[DocResult]) -> List[SourceRef]:
        # Чанкам собственных документов доверяем безусловно: доменного ключа у
        # doc://… нет, а карты доверия по веб-доменам здесь просто не существует.
        return [
            SourceRef(
                marker=f"[S{i + 1}]",
                title=r.title,
                url=r.url,
                content=r.content,
                trust_level=TrustLevel.HIGH,
                segment=r.segment,
            )
            for i, r in enumerate(results)
        ]

    def _store_memory_async(self, user_id: int, answer: str, results: List[DocResult],
                            question: str, strategy) -> None:
        def work() -> None:
            try:
                self._world_model.extract_and_store(user_id, answer, results, question, strategy)
            except Exception as exc:  # noqa: BLE001
                logger.warning("не удалось сохранить в мировую модель: %s", exc)

        threading.Thread(target=work, daemon=True).start()


# --------------------------------------------------------------------------- #
# Свободные функции
# --------------------------------------------------------------------------- #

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


def _prompt_sources(results: List[DocResult], max_content: int) -> List[dict]:
    items = []
    for i, r in enumerate(results):
        content = r.content
        if max_content > 0 and len(content) > max_content:
            content = content[:max_content] + "..."
        items.append(
            {"Index": i + 1, "Title": r.title, "URL": r.url, "Score": r.score, "Content": content}
        )
    return items


def _gap_block(verdict: Optional[JudgeResult], low_recall: bool) -> str:
    """Честная пометка вместо похода в интернет.

    Пробелы берём у судьи; если он молчал (выключен, упал или ничего не
    сформулировал), ограничиваемся первой строкой — придумывать за него нечего.
    """
    lines = [GAP_NOTICE]
    gaps = list(verdict.gaps) if verdict is not None else []
    if gaps:
        lines.append("Чего именно не хватает:")
        lines.extend(f"- {gap}" for gap in gaps)
    elif low_recall:
        lines.append(
            "По запросу нашлось слишком мало релевантных фрагментов — "
            "ответ построен на скудной выборке."
        )
    return "\n".join(lines)
