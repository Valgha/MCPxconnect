"""SQLite tables for the supervisor (same database as the trading journal)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS overrides (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    actor       TEXT NOT NULL,            -- user | agent | rule
    scope       TEXT NOT NULL,            -- global | strategy | symbol
    target      TEXT NOT NULL,            -- '*' | strategy name | symbol
    action      TEXT NOT NULL,            -- pause_entries | size_cap | flatten
    value       REAL,                     -- size multiplier for size_cap (0 < v <= 1)
    expires_at  TEXT,                     -- NULL = until revoked (user only)
    reason      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active',   -- active | revoked
    revoked_at  TEXT,
    revoked_by  TEXT,
    revoke_reason TEXT
);
CREATE INDEX IF NOT EXISTS ix_overrides_status ON overrides(status, expires_at);

CREATE TABLE IF NOT EXISTS agent_decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    kind        TEXT NOT NULL,            -- pre_market | intraday | post_market | adhoc
    actor       TEXT NOT NULL,            -- agent | rule | user
    summary     TEXT NOT NULL,            -- markdown review / rationale
    actions     TEXT,                     -- JSON list of actions taken (override ids etc.)
    proposals   TEXT,                     -- JSON list of risk-increasing ideas for the user
    brief_sha   TEXT                      -- hash of the briefing the decision was based on
);

CREATE TABLE IF NOT EXISTS news (
    uid          TEXT PRIMARY KEY,
    source       TEXT NOT NULL,
    published_at TEXT,
    title        TEXT NOT NULL,
    summary      TEXT,
    link         TEXT,
    symbols      TEXT,                    -- comma-separated matched symbols
    tags         TEXT,                    -- comma-separated event tags (results, rating, ...)
    fetched_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_news_published ON news(published_at);

CREATE TABLE IF NOT EXISTS events (
    uid     TEXT PRIMARY KEY,
    date    TEXT NOT NULL,
    symbol  TEXT,                         -- NULL = market-wide
    kind    TEXT NOT NULL,                -- results | expiry | rbi_policy | holiday | custom
    title   TEXT NOT NULL,
    source  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_date ON events(date);
"""


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open, ensure schema, commit on success, always close."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()
