"""Base agent — port of internal/agent/agent.go.

An agent takes a question + sources (+ world context + mandate), calls the LLM with its
specialist system prompt, then parses the result (optional structured JSON, else lenient
parsing of ``[Sx]`` source markers and an "Инсайты:" section).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from search.base import SearchResult

from .. import company, prompts
from ..config import env_bool
from ..models import ErrEmptyQuestion, Strategy

logger = logging.getLogger("core.agents")


# --------------------------------------------------------------------------- #
# Request / response
# --------------------------------------------------------------------------- #

@dataclass
class AgentRequest:
    question: str
    search_results: List[SearchResult] = field(default_factory=list)
    context: str = ""              # from World Model
    strategy: Optional[Strategy] = None
    mandate: str = ""
    # требования к форме отчёта, собранные под план запроса (company.brief_rules)
    brief_rules: str = ""
    # ключи агентов из плана; пусто — отбор по ключевым словам, как раньше
    agents: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.question.strip():
            raise ErrEmptyQuestion


@dataclass
class AgentResponse:
    agent_name: str
    content: str
    confidence: float
    source_refs: List[str] = field(default_factory=list)
    insights: List[str] = field(default_factory=list)


def structured_output_enabled() -> bool:
    return env_bool("AGENT_STRUCTURED_OUTPUT_ENABLED", False)


# --------------------------------------------------------------------------- #
# BaseAgent
# --------------------------------------------------------------------------- #

class BaseAgent:
    def __init__(self, name: str, expertise: List[str], keywords: List[str],
                 llm_client, key: str = "", prompt_file: str = "",
                 system_prompt: str = "") -> None:
        self._key = key or name
        self._name = name
        self._expertise = expertise
        self._keywords = keywords
        self._prompt_file = prompt_file
        self._system_prompt = system_prompt
        self._llm = llm_client

    def key(self) -> str:
        """Ключ типа агента (tech/market/...) — им оперирует план запроса."""
        return self._key

    def name(self) -> str:
        return self._name

    def system_prompt(self, brief_rules: str = "") -> str:
        """Системный промпт агента с правилами отчёта под текущий план.

        Рендерится на КАЖДЫЙ запрос: правила зависят от плана, а агенты создаются
        один раз при старте. Готовый ``system_prompt`` из конструктора (тесты,
        самодельные агенты) имеет приоритет.
        """
        if self._system_prompt:
            return self._system_prompt
        return prompts.render(self._prompt_file, {"ProductRules": brief_rules})

    def expertise(self) -> List[str]:
        return self._expertise

    def can_handle(self, question: str) -> float:
        """Keyword-overlap confidence in [0, 1]; min 0.5 if anything matched."""
        if not self._keywords:
            return 0.0
        q = question.lower()
        matches = sum(1 for kw in self._keywords if kw.lower() in q)
        if matches == 0:
            return 0.0
        conf = matches / len(self._keywords)
        return max(conf, 0.5)

    def process(self, req: AgentRequest) -> AgentResponse:
        req.validate()

        user_prompt = _build_user_prompt(req)
        try:
            content = self._llm.complete_with_system(
                self.system_prompt(req.brief_rules), user_prompt)
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM call failed: %s", exc)
            raise
        content = _normalize_citation_escapes(content)

        parsed = _StructuredOutput(confidence=-1.0)
        if structured_output_enabled():
            parsed = _parse_structured_agent_output(content)
            if parsed.answer:
                content = parsed.answer

        conf = self.can_handle(req.question)
        if conf < 0.5:
            conf = 0.5
        if 0 <= parsed.confidence <= 1:
            conf = parsed.confidence

        source_refs = _parse_source_refs(content)
        if parsed.source_refs:
            source_refs = _unique_source_refs(parsed.source_refs)
        insights = _parse_insights(content)
        if parsed.claims:
            insights = parsed.claims

        return AgentResponse(
            agent_name=self._name,
            content=content,
            confidence=conf,
            source_refs=source_refs,
            insights=insights,
        )


# --------------------------------------------------------------------------- #
# Structured output parsing (port of agent.go)
# --------------------------------------------------------------------------- #

@dataclass
class _StructuredOutput:
    answer: str = ""
    claims: List[str] = field(default_factory=list)
    source_refs: List[str] = field(default_factory=list)
    confidence: float = 0.0


def _parse_structured_agent_output(content: str) -> _StructuredOutput:
    content = extract_json_object(content)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return _parse_lenient_structured_agent_output(content)
    return _StructuredOutput(
        answer=data.get("answer", ""),
        claims=data.get("claims", []) or [],
        source_refs=data.get("source_refs", []) or [],
        confidence=float(data.get("confidence", 0.0) or 0.0),
    )


def _parse_lenient_structured_agent_output(content: str) -> _StructuredOutput:
    out = _StructuredOutput(confidence=-1.0)

    answer_re = re.compile(
        r'"answer"\s*:\s*"(.*?)"\s*,\s*"(claims|source_refs|confidence)"', re.DOTALL
    )
    m = answer_re.search(content)
    if m:
        out.answer = _clean_json_string_fragment(m.group(1))

    conf_re = re.compile(r'"confidence"\s*:\s*([0-9.]+)')
    m = conf_re.search(content)
    if m:
        try:
            out.confidence = float(m.group(1))
        except ValueError:
            pass

    out.source_refs = _parse_source_refs(content)
    return out


def _clean_json_string_fragment(value: str) -> str:
    value = value.replace("\\n", "\n").replace('\\"', '"')
    value = _normalize_citation_escapes(value)
    return value.strip()


def _normalize_citation_escapes(value: str) -> str:
    return value.replace("\\[", "[").replace("\\]", "]")


def extract_json_object(content: str) -> str:
    """Brace-matching extraction of the first top-level JSON object (port of Go)."""
    start = content.find("{")
    if start == -1:
        return content
    depth = 0
    for i in range(start, len(content)):
        c = content[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return content[start:i + 1]
    return content[start:]


def _build_user_prompt(req: AgentRequest) -> str:
    sources = [
        {"Index": i + 1, "Title": r.title, "URL": r.url, "Content": r.content}
        for i, r in enumerate(req.search_results)
    ]
    return prompts.render(
        "agent_user.tmpl",
        {
            "Question": req.question,
            "Company": company.profile_text(),
            "Context": req.context,
            "Sources": sources,
            "Mandate": req.mandate,
            "Structured": structured_output_enabled(),
        },
    )


def _parse_insights(content: str) -> List[str]:
    # (?i)инсайты:\s*\n((?:[-•*]\s*.+\n?)+)
    m = re.search(r"инсайты:\s*\n((?:[-•*]\s*.+\n?)+)", content, re.IGNORECASE)
    if not m:
        return []
    insights = []
    for item in re.findall(r"[-•*]\s*(.+)", m.group(1)):
        s = item.strip()
        if s:
            insights.append(s)
    return insights


def _parse_source_refs(content: str) -> List[str]:
    matches = re.findall(r"\[S\d+\]", content)
    return _unique_source_refs(matches)


def _unique_source_refs(items: List[str]) -> List[str]:
    seen = set()
    refs = []
    for item in items:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            refs.append(item)
    return refs
