"""Event calendar: computed F&O expiries + user-maintained dates (results, RBI policy, holidays).

Results / board-meeting dates and RBI policy dates come from config/events.yaml, which you
keep up to date from official sources (NSE/BSE announcements, RBI). We don't scrape NSE.
Expiries are computed; if an expiry day is a holiday it moves to the previous trading
day — add that as an `expiry` entry in events.yaml to correct it.
"""

from __future__ import annotations

import calendar
import hashlib
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

from .db import connect

KINDS = ("results", "expiry", "rbi_policy", "holiday", "custom")


@dataclass(frozen=True)
class Event:
    date: date
    kind: str
    title: str
    symbol: str | None = None
    source: str = "computed"

    @property
    def uid(self) -> str:
        return hashlib.sha1(f"{self.date}|{self.kind}|{self.symbol}|{self.title}".encode()).hexdigest()


def expiries(start: date, end: date, weekday: int = 1) -> list[Event]:
    """Weekly NIFTY expiry on `weekday` and monthly index expiry on the last such weekday."""
    out = []
    d = start + timedelta(days=(weekday - start.weekday()) % 7)
    while d <= end:
        last_day = calendar.monthrange(d.year, d.month)[1]
        monthly = d + timedelta(days=7) > date(d.year, d.month, last_day)
        out.append(Event(d, "expiry", "Monthly index F&O expiry" if monthly else "Weekly NIFTY expiry",
                         None, "computed"))
        d += timedelta(days=7)
    return out


def load_events_file(path: Path) -> list[Event]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = []
    for e in raw.get("events") or []:
        kind = str(e.get("kind", "custom"))
        if kind not in KINDS:
            raise ValueError(f"{path}: unknown event kind {kind!r} (use one of {KINDS})")
        d = e["date"] if isinstance(e["date"], date) else datetime.strptime(str(e["date"]), "%Y-%m-%d").date()
        sym = str(e["symbol"]).upper() if e.get("symbol") else None
        out.append(Event(d, kind, str(e.get("title") or kind), sym, "events.yaml"))
    return out


def sync(db_path: Path, events_file: Path, weekday: int = 1, days_ahead: int = 60) -> int:
    today = date.today()
    events = expiries(today - timedelta(days=7), today + timedelta(days=days_ahead), weekday)
    events += load_events_file(events_file)
    with connect(db_path) as conn:
        conn.execute("DELETE FROM events WHERE source = 'computed'")
        conn.execute("DELETE FROM events WHERE source = 'events.yaml'")
        for e in events:
            conn.execute("INSERT OR REPLACE INTO events (uid, date, symbol, kind, title, source)"
                         " VALUES (?,?,?,?,?,?)", (e.uid, e.date.isoformat(), e.symbol, e.kind,
                                                   e.title, e.source))
    return len(events)


def upcoming(db_path: Path, days: int = 3, start: date | None = None) -> list[dict]:
    start = start or date.today()
    end = start + timedelta(days=days)
    with connect(db_path) as conn:
        rows = conn.execute("SELECT date, symbol, kind, title, source FROM events"
                            " WHERE date >= ? AND date <= ? ORDER BY date, kind",
                            (start.isoformat(), end.isoformat())).fetchall()
    return [dict(r) for r in rows]
