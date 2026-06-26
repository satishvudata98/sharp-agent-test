"""SQLite-backed conversation history store.

Uses Python's built-in sqlite3 — no extra dependencies.
Persists across server restarts to ./data/conversations.db (configurable).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    """Stores threads and turns in a local SQLite database."""

    def __init__(self, db_path: str = "./data/conversations.db") -> None:
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── Internal helpers ──────────────────────────────────────────────────────

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    thread_id   TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    title       TEXT NOT NULL DEFAULT 'New Chat',
                    created_at  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_threads_customer
                    ON threads(customer_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS turns (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id   TEXT NOT NULL,
                    role        TEXT NOT NULL CHECK(role IN ('user','assistant')),
                    content     TEXT NOT NULL,
                    next_actions TEXT NOT NULL DEFAULT '[]',
                    citations    TEXT NOT NULL DEFAULT '[]',
                    escalated    INTEGER NOT NULL DEFAULT 0,
                    escalation_ticket_id TEXT,
                    created_at  TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(thread_id)
                );
                CREATE INDEX IF NOT EXISTS idx_turns_thread
                    ON turns(thread_id, id ASC);
                """
            )
            # Lightweight migration for DBs created before metadata columns existed.
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(turns)").fetchall()
            }
            if "next_actions" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN next_actions TEXT NOT NULL DEFAULT '[]'")
            if "citations" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN citations TEXT NOT NULL DEFAULT '[]'")
            if "escalated" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN escalated INTEGER NOT NULL DEFAULT 0")
            if "escalation_ticket_id" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN escalation_ticket_id TEXT")

    # ── Public API ────────────────────────────────────────────────────────────

    def create_thread(self, customer_id: str, thread_id: str | None = None) -> str:
        """Create a new thread and return its thread_id."""
        tid = thread_id or str(uuid.uuid4())
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO threads (thread_id, customer_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (tid, customer_id, "New Chat", now, now),
            )
        return tid

    def ensure_thread(self, thread_id: str, customer_id: str) -> None:
        """Create thread if it does not already exist."""
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO threads (thread_id, customer_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (thread_id, customer_id, "New Chat", now, now),
            )

    def save_turn(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        next_actions: list[str] | None = None,
        citations: list[str] | None = None,
        escalated: bool = False,
        escalation_ticket_id: str | None = None,
    ) -> None:
        """Append a turn to the thread and update thread timestamp."""
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO turns (
                    thread_id, role, content, next_actions, citations,
                    escalated, escalation_ticket_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    role,
                    content,
                    json.dumps(next_actions or []),
                    json.dumps(citations or []),
                    1 if escalated else 0,
                    escalation_ticket_id,
                    now,
                ),
            )
            conn.execute(
                "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )

    def set_title(self, thread_id: str, title: str) -> None:
        """Set the display title for a thread (called after first user message)."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE threads SET title = ? WHERE thread_id = ? AND title = 'New Chat'",
                (title[:80], thread_id),
            )

    def get_history(self, thread_id: str) -> list[dict]:
        """Return all turns for a thread ordered oldest-first."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT role, content, created_at, next_actions, citations, escalated, escalation_ticket_id
                FROM turns WHERE thread_id = ? ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()
        parsed: list[dict] = []
        for r in rows:
            row = dict(r)
            try:
                row["next_actions"] = json.loads(row.get("next_actions") or "[]")
            except Exception:
                row["next_actions"] = []
            try:
                row["citations"] = json.loads(row.get("citations") or "[]")
            except Exception:
                row["citations"] = []
            row["escalated"] = bool(row.get("escalated"))
            parsed.append(row)
        return parsed

    def list_threads(self, customer_id: str) -> list[dict]:
        """Return threads for a customer ordered newest-first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT thread_id, title, created_at, updated_at FROM threads "
                "WHERE customer_id = ? ORDER BY updated_at DESC",
                (customer_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict | None:
        """Return thread metadata or None if not found."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT thread_id, customer_id, title, created_at, updated_at "
                "FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        return dict(row) if row else None
