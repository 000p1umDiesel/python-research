"""Local trusted-source store — port of internal/service/source.go (+ its repo).

Single-user CLI: sources are kept in a local JSON file instead of Postgres. Behaviour
mirrors the Go SourceService: URL validation, per-user cap (MAX_SOURCES_PER_USER),
default TrustMedium for user-added, TrustHigh for seed imports, and name = domain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .models import (
    MAX_SOURCES_PER_USER,
    ErrSourceLimitReached,
    ErrSourceNotFound,
    Source,
    TrustLevel,
)


class SourceStore:
    def __init__(self, path: Path, seed_path: Path) -> None:
        self._path = path
        self._seed_path = seed_path
        self._sources: List[Source] = []
        self._next_id = 1
        self._load()

    # --- persistence ------------------------------------------------------- #

    def _load(self) -> None:
        if not self._path.exists():
            return
        data = json.loads(self._path.read_text("utf-8"))
        self._sources = [
            Source(
                id=item["id"],
                url=item["url"],
                name=item.get("name", ""),
                trust_level=TrustLevel(item.get("trust_level", "medium")),
                is_user_added=item.get("is_user_added", True),
                segment=item.get("segment", ""),
            )
            for item in data.get("sources", [])
        ]
        self._next_id = data.get("next_id", len(self._sources) + 1)

    def _save(self) -> None:
        payload = {
            "next_id": self._next_id,
            "sources": [
                {
                    "id": s.id,
                    "url": s.url,
                    "name": s.name,
                    "trust_level": s.trust_level.value,
                    "is_user_added": s.is_user_added,
                    "segment": s.segment,
                }
                for s in self._sources
            ],
        }
        self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")

    # --- operations (mirror SourceService) --------------------------------- #

    def add(self, url: str) -> Source:
        # segment остаётся пустым для пользовательских источников.
        # TODO: дать выбор сегмента в команде /add (rf/it/consulting).
        source = Source(url=url, trust_level=TrustLevel.MEDIUM, is_user_added=True)
        source.validate()  # raises ErrInvalidURL
        if len(self._sources) >= MAX_SOURCES_PER_USER:
            raise ErrSourceLimitReached
        source.name = source.domain()
        source.id = self._next_id
        self._next_id += 1
        self._sources.append(source)
        self._save()
        return source

    def remove(self, source_id: int) -> None:
        before = len(self._sources)
        self._sources = [s for s in self._sources if s.id != source_id]
        if len(self._sources) == before:
            raise ErrSourceNotFound
        self._save()

    def list(self) -> List[Source]:
        return list(self._sources)

    def set_trust_level(self, source_id: int, level: TrustLevel) -> None:
        for s in self._sources:
            if s.id == source_id:
                s.trust_level = level
                self._save()
                return
        raise ErrSourceNotFound

    def import_seed(self) -> int:
        """Import the bundled seed sources (TrustHigh by default), skipping existing URLs.

        ``segment`` и ``trust_level`` берутся из seed-файла, если они там указаны:
        без этого размеченные сегментом источники приезжали бы без тега и выпадали
        из сегментного поиска.
        """
        seeds = json.loads(self._seed_path.read_text("utf-8"))
        existing = {s.url for s in self._sources}
        imported = 0
        for seed in seeds:
            if seed["url"] in existing:
                continue
            self._sources.append(
                Source(
                    id=self._next_id,
                    url=seed["url"],
                    name=seed.get("name", ""),
                    trust_level=TrustLevel(seed.get("trust_level", TrustLevel.HIGH.value)),
                    is_user_added=False,
                    segment=seed.get("segment", ""),
                )
            )
            self._next_id += 1
            imported += 1
        if imported:
            self._save()
        return imported
