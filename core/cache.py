"""In-memory TTL cache — port of internal/cache/memory.

Used to cache search results per (query, domains) key within a REPL session.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional, Tuple


class TTLCache:
    def __init__(self) -> None:
        self._data: dict[str, Tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Tuple[Optional[Any], bool]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None, False
            value, expires_at = entry
            if expires_at and time.monotonic() > expires_at:
                del self._data[key]
                return None, False
            return value, True

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        expires_at = time.monotonic() + ttl_seconds if ttl_seconds > 0 else 0.0
        with self._lock:
            self._data[key] = (value, expires_at)
