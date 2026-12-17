"""SQLite-backed two-layer session memory and state store.

Layer 1: Rolling window of the last 6 conversation turns (keeps token usage steady).
Layer 2: Structured JSON session state (active filters, recently shown products,
         verified order IDs, and short-TTL tool-call cache).
"""

from contextlib import closing
import json
import sqlite3
import time
from typing import Any, Optional

MAX_HISTORY_TURNS = 6
CACHE_TTL_SECONDS = 300  # 5 minutes for live inventory/catalog freshness


class SessionStore:
    def __init__(self, db_path: str = "shopassist_sessions.db") -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    history_json TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _default_state(self) -> dict[str, Any]:
        return {
            "active_filters": {},
            "recent_products": [],
            "verified_order_id": None,
            "last_topic": None,
            "tool_cache": {},
        }

    def get_session(self, session_id: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT history_json, state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return [], self._default_state()
        return json.loads(row[0]), json.loads(row[1])

    def save_session(
        self,
        session_id: str,
        history: list[dict[str, str]],
        state: dict[str, Any],
    ) -> None:
        # Keep only the rolling window of the last MAX_HISTORY_TURNS turns (2 messages/turn)
        trimmed_history = history[-(MAX_HISTORY_TURNS * 2) :]
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, history_json, state_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    history_json = excluded.history_json,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, json.dumps(trimmed_history), json.dumps(state), time.time()),
            )
            conn.commit()

    def reset_session(self, session_id: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()

    @staticmethod
    def get_cached_tool_result(state: dict[str, Any], cache_key: str) -> Optional[dict[str, Any]]:
        cache = state.get("tool_cache", {})
        entry = cache.get(cache_key)
        if not entry:
            return None
        if time.time() - entry.get("ts", 0) > CACHE_TTL_SECONDS:
            cache.pop(cache_key, None)
            return None
        return entry.get("result")

    @staticmethod
    def set_cached_tool_result(
        state: dict[str, Any], cache_key: str, result: dict[str, Any]
    ) -> None:
        cache = state.setdefault("tool_cache", {})
        cache[cache_key] = {"ts": time.time(), "result": result}
