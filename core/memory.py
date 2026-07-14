"""World model (agent memory) — port of internal/service/worldmodel.go.

get_relevant_context: keyword-search stored facts and build a context string.
extract_and_store: LLM-extract facts+entities from an answer and persist (with dedup).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import List

from search.base import SearchResult

from . import prompts
from .models import (
    Entity,
    EntityType,
    Fact,
    ResearchSession,
    Strategy,
)

logger = logging.getLogger("core.memory")

MAX_CONTEXT_SIZE = 2000

EXTRACTION_SYSTEM_PROMPT = prompts.text("extraction_system.md")

# Port of worldmodel.go extractKeywords stop-word set (verbatim).
_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "about", "above", "after",
    "again", "all", "also", "and", "any", "because", "before", "between",
    "but", "by", "can", "for", "from", "how", "if", "in", "into", "it",
    "its", "just", "me", "more", "most", "no", "not", "of", "on", "or",
    "other", "out", "over", "own", "same", "so", "some", "such", "than",
    "that", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "up", "very", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "you", "your",
    "tell",
}


def extract_keywords(question: str) -> List[str]:
    keywords = []
    for word in question.lower().split():
        word = word.strip(".,?!;:\"'()[]{}")
        if word and word not in _STOP_WORDS:
            keywords.append(word)
    return keywords


class WorldModel:
    def __init__(self, store, llm_client) -> None:
        self._store = store
        self._llm = llm_client

    # --- retrieval --------------------------------------------------------- #

    def get_relevant_context(self, user_id: int, question: str) -> str:
        if not question:
            return ""
        keywords = extract_keywords(question)
        if not keywords:
            return ""

        fact_set = {}
        for keyword in keywords:
            if len(keyword) < 3:  # skip very short words
                continue
            try:
                for fact in self._store.search_facts(user_id, keyword):
                    fact_set[fact.id] = fact
            except Exception as exc:  # noqa: BLE001
                logger.warning("search facts failed for %r: %s", keyword, exc)

        if not fact_set:
            return ""

        lines = ["Relevant facts from previous research:\n"]
        length = len(lines[0])
        for fact in fact_set.values():
            fact_line = f"- {fact.content}"
            if fact.source_url:
                fact_line += f" (source: {fact.source_url})"
            fact_line += "\n"
            if length + len(fact_line) > MAX_CONTEXT_SIZE:
                break
            lines.append(fact_line)
            length += len(fact_line)
        return "".join(lines)

    # --- extraction / storage --------------------------------------------- #

    def extract_and_store(
        self,
        user_id: int,
        answer: str,
        sources: List[SearchResult],
        question: str,
        strategy: Strategy,
    ) -> None:
        session = ResearchSession(
            id=str(uuid.uuid4()),
            user_id=user_id,
            question=question,
            strategy=str(strategy.type.value),
            created_at=datetime.now(),
        )
        self._store.create_session(session)

        prompt = self._build_extraction_prompt(answer, sources)
        response = self._llm.complete_with_system(EXTRACTION_SYSTEM_PROMPT, prompt)

        extracted = self._parse_extraction_response(response)

        for f in extracted.get("facts", []):
            try:
                self._save_fact(user_id, session.id, f)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to save fact: %s", exc)

        for e in extracted.get("entities", []):
            try:
                self._save_entity(user_id, session.id, e)
            except Exception as exc:  # noqa: BLE001
                logger.warning("failed to save entity: %s", exc)

        logger.info(
            "extracted and stored world model data: facts=%d entities=%d",
            len(extracted.get("facts", [])),
            len(extracted.get("entities", [])),
        )

    def _build_extraction_prompt(self, answer: str, sources: List[SearchResult]) -> str:
        return prompts.render(
            "extraction_user.tmpl",
            {
                "Answer": answer,
                "Sources": [{"Title": s.title, "URL": s.url} for s in sources],
            },
        )

    @staticmethod
    def _parse_extraction_response(response: str) -> dict:
        # strip markdown code fences if the LLM added them (port of Go logic)
        cleaned = response
        if response.strip().startswith("```"):
            lines = response.split("\n")
            json_lines = []
            in_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_block = not in_block
                    continue
                if in_block:
                    json_lines.append(line)
            cleaned = "\n".join(json_lines)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {"facts": [], "entities": []}

    def _save_fact(self, user_id: int, session_id: str, f: dict) -> None:
        content = (f.get("content") or "").strip()
        if not content:
            return
        existing = self._store.find_fact_by_content(user_id, content)
        if existing is not None:
            self._store.add_fact_to_session(session_id, existing.id)
            return
        fact = Fact(
            id=str(uuid.uuid4()),
            user_id=user_id,
            content=content,
            source_url=f.get("source_url", "") or "",
            confidence=float(f.get("confidence", 0.0) or 0.0),
            extracted_at=datetime.now(),
        )
        self._store.create_fact(fact)
        self._store.add_fact_to_session(session_id, fact.id)

    def _save_entity(self, user_id: int, session_id: str, e: dict) -> None:
        name = (e.get("name") or "").strip()
        if not name:
            return
        etype = e.get("type", "")
        if not EntityType.is_valid(etype):
            logger.debug("skipping entity with invalid type: %s (%s)", name, etype)
            return

        attributes = e.get("attributes") or {}
        existing = self._store.get_entity_by_name(user_id, name)
        if existing is not None:
            existing.attributes.update(attributes)
            existing.last_seen_at = datetime.now()
            self._store.update_entity(existing)
            self._store.add_entity_to_session(session_id, existing.id)
            return

        entity = Entity(
            id=str(uuid.uuid4()),
            user_id=user_id,
            name=name,
            type=EntityType(etype),
            attributes=dict(attributes),
            first_seen_at=datetime.now(),
            last_seen_at=datetime.now(),
        )
        self._store.create_entity(entity)
        self._store.add_entity_to_session(session_id, entity.id)
