from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class SQLiteCache:
    """Tiny persistent JSON key/value cache with TTL (stdlib only).

    Use ":memory:" for an in-memory cache (tests). Calls are short, so they are made
    synchronously; a lock makes the single connection safe across threads.
    """

    def __init__(self, path: str | Path = ":memory:", ttl_s: int = 7 * 24 * 3600) -> None:
        self.ttl_s = ttl_s
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, ts REAL NOT NULL)"
        )
        self._db.commit()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT value, ts FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        value, ts = row
        if self.ttl_s >= 0 and time.time() - ts > self.ttl_s:
            return None
        return json.loads(value)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cache (key, value, ts) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False), time.time()),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
