"""Deterministic risk rules that turn a briefing into SUGGESTED overrides.

The agent reviews these (accepts, rejects, or adds its own). They can also be applied
automatically with `supervisor apply-rules` (actor = "rule"). All suggestions reduce risk.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta

from .news import ALIASES

MARKET_CLOSE = time(15, 30)


@dataclass(frozen=True)
class Suggestion:
    scope: str
    target: str
    action: str
    expires_at: datetime
    reason: str
    severity: str = "medium"      # low | medium | high
    value: float | None = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["expires_at"] = self.expires_at.isoformat(sep=" ", timespec="minutes")
        return d


def underlying(symbol: str) -> str:
    """SBIN-EQ -> SBIN; NIFTY25DEC24000CE -> NIFTY; BANKNIFTY... -> BANKNIFTY."""
    s = symbol.upper().split(":")[-1]
    if s.endswith("-EQ"):
        return s[:-3]
    for key in sorted(ALIASES, key=len, reverse=True):
        if s.startswith(key.upper()):
            return key
    return re.split(r"\d", s, maxsplit=1)[0] or s


def _eod(d: date) -> datetime:
    return datetime.combine(d, MARKET_CLOSE)


def suggest(brief: dict, now: datetime | None = None) -> list[Suggestion]:
    now = now or datetime.now()
    today = now.date()
    out: list[Suggestion] = []
    watch = {underlying(s): s for s in brief.get("watchlist", [])}

    # 1. results / board meetings for traded names: no new entries until the day after
    for ev in brief.get("events", []):
        ev_date = date.fromisoformat(ev["date"])
        sym = ev.get("symbol")
        if ev["kind"] == "results" and sym and sym in watch and ev_date <= today + timedelta(days=1):
            out.append(Suggestion("symbol", watch[sym], "pause_entries", _eod(ev_date + timedelta(days=1)),
                                  f"{sym} results on {ev_date}: gap risk around the announcement", "high"))
        if ev["kind"] == "rbi_policy" and ev_date == today:
            out.append(Suggestion("global", "*", "size_cap", _eod(today),
                                  "RBI policy decision today: halve position size", "medium", 0.5))
        if ev["kind"] == "expiry" and ev_date == today and "Monthly" in ev["title"]:
            out.append(Suggestion("global", "*", "size_cap", _eod(today),
                                  "Monthly F&O expiry today: elevated volatility, halve size", "low", 0.5))
        if ev["kind"] == "holiday" and ev_date == today:
            out.append(Suggestion("global", "*", "pause_entries", _eod(today),
                                  "Exchange holiday per events.yaml", "low"))

    # 2. adverse news on traded names in the last day
    for n in brief.get("news", []):
        tags = set(filter(None, (n.get("tags") or "").split(",")))
        for sym in filter(None, (n.get("symbols") or "").split(",")):
            if sym in watch and tags & {"regulatory", "deal"}:
                out.append(Suggestion("symbol", watch[sym], "pause_entries", _eod(today),
                                      f"News flag ({', '.join(sorted(tags))}): {n['title'][:120]}", "high"))

    # 3. P&L / execution health
    perf = brief.get("performance", {})
    max_loss = perf.get("max_daily_loss") or 0
    pnl_today = perf.get("realized_pnl_today") or 0
    if max_loss and pnl_today <= -0.5 * max_loss:
        out.append(Suggestion("global", "*", "size_cap", _eod(today),
                              f"Down {pnl_today:.0f} today (>= 50% of daily limit {max_loss:.0f}): halve size",
                              "high", 0.5))
    slip = perf.get("slippage_today") or {}
    expected = perf.get("expected_slippage_pct") or 0
    if slip.get("orders", 0) >= 5 and expected and slip.get("avg_pct", 0) > 2 * expected:
        out.append(Suggestion("global", "*", "size_cap", _eod(today),
                              f"Live slippage {slip['avg_pct']:.3f}% is > 2x the {expected}% assumed", "medium", 0.5))

    # 4. bot health
    status = brief.get("bot_status") or {}
    if status.get("running") and status.get("feed") == "disconnected":
        out.append(Suggestion("global", "*", "pause_entries", now + timedelta(minutes=30),
                              "Tick feed disconnected: pause entries until it recovers", "high"))
    if status.get("running") and (status.get("age_seconds") or 0) > 180:
        out.append(Suggestion("global", "*", "pause_entries", now + timedelta(minutes=30),
                              f"Bot status is {status['age_seconds']:.0f}s old: bot may be stuck", "high"))

    # de-duplicate (same scope/target/action), keep the most severe
    rank = {"high": 0, "medium": 1, "low": 2}
    best: dict[tuple, Suggestion] = {}
    for s in sorted(out, key=lambda s: rank[s.severity]):
        best.setdefault((s.scope, s.target, s.action), s)
    return [s for s in best.values() if s.expires_at > now]
