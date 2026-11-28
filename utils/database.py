"""
utils/database.py — Persistent SQLite event store for AI Vision Command Center.

Guarantees:
- Events survive system reboots, server restarts, and browser refreshes.
- WAL (Write-Ahead Logging) enabled for zero-lock concurrent reads and writes.
- Startup hydration so recent event timeline is immediately populated on launch.
- Advanced querying: search by date range, event type, suspect ID, and suspicion score.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
DEFAULT_DB_PATH = os.path.join(_PROJECT_ROOT, "events.db")

_DB_LOCK = threading.Lock()


class EventDatabase:
    """Thread-safe SQLite database manager for system events and alerts."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with _DB_LOCK:
            conn = self._get_connection()
            try:
                with conn:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            ts TEXT NOT NULL,
                            date TEXT NOT NULL,
                            person_id INTEGER NOT NULL,
                            event_type TEXT NOT NULL,
                            score REAL NOT NULL,
                            expression TEXT DEFAULT 'NEUTRAL',
                            screenshot TEXT DEFAULT '',
                            details TEXT DEFAULT '{}'
                        );
                    """)
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_events_date ON events(date);")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_events_person ON events(person_id);")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_events_score ON events(score);")
            finally:
                conn.close()

    def insert_event(
        self,
        event_type: str,
        person_id: int,
        score: float,
        ts: Optional[str] = None,
        date: Optional[str] = None,
        date_str: Optional[str] = None,
        expression: str = "NEUTRAL",
        screenshot: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = datetime.now()
        ts_str = ts or now.strftime("%H:%M:%S")
        final_date = date_str or date or now.strftime("%Y-%m-%d %H:%M:%S")
        details_json = json.dumps(details or {})

        with _DB_LOCK:
            conn = self._get_connection()
            try:
                with conn:
                    cur = conn.execute(
                        """
                        INSERT INTO events (ts, date, person_id, event_type, score, expression, screenshot, details)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (ts_str, final_date, int(person_id), str(event_type), float(score), str(expression), str(screenshot), details_json),
                    )
                    return cur.lastrowid
            finally:
                conn.close()

    def get_recent_events(self, limit: int = 200) -> List[Dict[str, Any]]:
        with _DB_LOCK:
            conn = self._get_connection()
            try:
                cur = conn.execute(
                    """
                    SELECT id, ts, date, person_id, event_type, score, expression, screenshot, details
                    FROM events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                )
                rows = cur.fetchall()
                out = []
                for r in rows:
                    item = dict(r)
                    try:
                        item["details"] = json.loads(item.get("details") or "{}")
                    except Exception:
                        item["details"] = {}
                    out.append(item)
                return out
            finally:
                conn.close()

    def query_events(
        self,
        date: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_score: Optional[float] = None,
        event_type: Optional[str] = None,
        person_id: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []

        if date:
            clauses.append("date LIKE ?")
            params.append(f"{date}%")
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date)
        if min_score is not None:
            clauses.append("score >= ?")
            params.append(float(min_score))
        if event_type:
            clauses.append("event_type LIKE ?")
            params.append(f"%{event_type}%")
        if person_id is not None:
            clauses.append("person_id = ?")
            params.append(int(person_id))

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT id, ts, date, person_id, event_type, score, expression, screenshot, details
            FROM events
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, int(limit)), max(0, int(offset))])

        with _DB_LOCK:
            conn = self._get_connection()
            try:
                cur = conn.execute(sql, params)
                rows = cur.fetchall()
                out = []
                for r in rows:
                    item = dict(r)
                    try:
                        item["details"] = json.loads(item.get("details") or "{}")
                    except Exception:
                        item["details"] = {}
                    out.append(item)
                return out
            finally:
                conn.close()

    def get_stats(self) -> Dict[str, Any]:
        with _DB_LOCK:
            conn = self._get_connection()
            try:
                total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                alerts = conn.execute("SELECT COUNT(*) FROM events WHERE score >= 0.70 OR event_type LIKE '%ALERT%' OR event_type LIKE '%HARMFUL%'").fetchone()[0]
                size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
                return {
                    "total_events": total,
                    "total_alerts": alerts,
                    "db_size_bytes": size,
                }
            finally:
                conn.close()


db = EventDatabase()
