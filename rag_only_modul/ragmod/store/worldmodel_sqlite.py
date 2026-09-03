"""SQLite-backed world-model store — replaces internal/repository/postgres/worldmodel.go.

Schema mirrors migrations/002_world_model.up.sql (facts, entities, entity_attributes,
research_sessions, session_facts, session_entities). Single-user local CLI, so there is
no FK to a users table.

DEVIATION (flagged): the Go SearchFacts uses Postgres russian full-text search
(to_tsvector/plainto_tsquery). SQLite has no such stemming, so keyword search here is a
case-insensitive substring LIKE. Behaviour is close for the single-keyword lookups the
memory layer performs.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ..core.models import Entity, EntityType, Fact, ResearchSession

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    source_url TEXT,
    confidence REAL DEFAULT 1.0,
    extracted_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_facts_user ON facts(user_id);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    first_seen_at TEXT DEFAULT (datetime('now')),
    last_seen_at TEXT DEFAULT (datetime('now')),
    UNIQUE(user_id, name)
);

CREATE TABLE IF NOT EXISTS entity_attributes (
    entity_id TEXT REFERENCES entities(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (entity_id, key)
);

CREATE TABLE IF NOT EXISTS research_sessions (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    strategy TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS session_facts (
    session_id TEXT REFERENCES research_sessions(id),
    fact_id TEXT REFERENCES facts(id),
    PRIMARY KEY (session_id, fact_id)
);

CREATE TABLE IF NOT EXISTS session_entities (
    session_id TEXT REFERENCES research_sessions(id),
    entity_id TEXT REFERENCES entities(id),
    PRIMARY KEY (session_id, entity_id)
);
"""


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


class WorldModelStore:
    """Synchronous SQLite repository matching the Go WorldModelRepository interface."""

    def __init__(self, db_path: Path) -> None:
        # check_same_thread=False + a reentrant lock so the background memory-write
        # thread (started by the pipeline) can share this connection safely.
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- facts ------------------------------------------------------------- #

    def create_fact(self, fact: Fact) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO facts (id, user_id, content, source_url, confidence, extracted_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    fact.id,
                    fact.user_id,
                    fact.content,
                    fact.source_url or None,
                    fact.confidence,
                    (fact.extracted_at or datetime.now()).isoformat(),
                ),
            )
            self._conn.commit()

    def find_fact_by_content(self, user_id: int, content: str) -> Optional[Fact]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE user_id = ? AND content = ? LIMIT 1",
                (user_id, content),
            ).fetchone()
            return self._row_to_fact(row) if row else None

    def search_facts(self, user_id: int, query: str) -> List[Fact]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM facts WHERE user_id = ? AND lower(content) LIKE ? "
                "ORDER BY extracted_at DESC LIMIT 20",
                (user_id, f"%{query.lower()}%"),
            ).fetchall()
            return [self._row_to_fact(r) for r in rows]

    def get_facts_by_user(self, user_id: int, limit: int = 0) -> List[Fact]:
        with self._lock:
            sql = "SELECT * FROM facts WHERE user_id = ? ORDER BY extracted_at DESC"
            params: tuple = (user_id,)
            if limit > 0:
                sql += " LIMIT ?"
                params = (user_id, limit)
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_fact(r) for r in rows]

    # --- entities ---------------------------------------------------------- #

    def create_entity(self, entity: Entity) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO entities (id, user_id, name, type, first_seen_at, last_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entity.id,
                    entity.user_id,
                    entity.name,
                    str(entity.type.value if isinstance(entity.type, EntityType) else entity.type),
                    (entity.first_seen_at or datetime.now()).isoformat(),
                    (entity.last_seen_at or datetime.now()).isoformat(),
                ),
            )
            self._insert_attributes(entity.id, entity.attributes)
            self._conn.commit()

    def get_entity_by_name(self, user_id: int, name: str) -> Optional[Entity]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM entities WHERE user_id = ? AND name = ? LIMIT 1",
                (user_id, name),
            ).fetchone()
            if not row:
                return None
            return self._row_to_entity(row)

    def update_entity(self, entity: Entity) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE entities SET last_seen_at = ? WHERE id = ?",
                ((entity.last_seen_at or datetime.now()).isoformat(), entity.id),
            )
            self._insert_attributes(entity.id, entity.attributes)
            self._conn.commit()

    def get_entities_by_user(self, user_id: int) -> List[Entity]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM entities WHERE user_id = ? ORDER BY last_seen_at DESC",
                (user_id,),
            ).fetchall()
            return [self._row_to_entity(r) for r in rows]

    # --- sessions ---------------------------------------------------------- #

    def create_session(self, session: ResearchSession) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO research_sessions (id, user_id, question, strategy, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    session.id,
                    session.user_id,
                    session.question,
                    session.strategy,
                    (session.created_at or datetime.now()).isoformat(),
                ),
            )
            self._conn.commit()

    def get_recent_sessions(self, user_id: int, limit: int) -> List[ResearchSession]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM research_sessions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [
            ResearchSession(
                id=r["id"],
                user_id=r["user_id"],
                question=r["question"],
                strategy=r["strategy"] or "",
                created_at=_parse_ts(r["created_at"]),
            )
            for r in rows
        ]

    def add_fact_to_session(self, session_id: str, fact_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO session_facts (session_id, fact_id) VALUES (?, ?)",
                (session_id, fact_id),
            )
            self._conn.commit()

    def add_entity_to_session(self, session_id: str, entity_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO session_entities (session_id, entity_id) VALUES (?, ?)",
                (session_id, entity_id),
            )
            self._conn.commit()

    # --- helpers ----------------------------------------------------------- #

    def _insert_attributes(self, entity_id: str, attrs: dict) -> None:
        for key, value in (attrs or {}).items():
            self._conn.execute(
                "INSERT OR REPLACE INTO entity_attributes (entity_id, key, value) VALUES (?, ?, ?)",
                (entity_id, key, value),
            )

    def _load_attributes(self, entity_id: str) -> dict:
        rows = self._conn.execute(
            "SELECT key, value FROM entity_attributes WHERE entity_id = ?",
            (entity_id,),
        ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> Fact:
        return Fact(
            id=row["id"],
            user_id=row["user_id"],
            content=row["content"],
            source_url=row["source_url"] or "",
            confidence=row["confidence"] if row["confidence"] is not None else 1.0,
            extracted_at=_parse_ts(row["extracted_at"]),
        )

    def _row_to_entity(self, row: sqlite3.Row) -> Entity:
        return Entity(
            id=row["id"],
            user_id=row["user_id"],
            name=row["name"],
            type=EntityType(row["type"]) if EntityType.is_valid(row["type"]) else EntityType.CONCEPT,
            attributes=self._load_attributes(row["id"]),
            first_seen_at=_parse_ts(row["first_seen_at"]),
            last_seen_at=_parse_ts(row["last_seen_at"]),
        )
