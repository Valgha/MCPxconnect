"""Risk overrides: the only way the agent can influence trading.

Every action REDUCES risk:
  pause_entries  no new entries for the target
  size_cap       new positions sized at `value` x normal (0 < value <= 1)
  flatten        close open positions for the target and block new entries

Permission rules (enforced here, not just by prompt):
  * agent/rule overrides need a reason and must expire within `agent_max_override_hours`
  * the agent may revoke only agent/rule overrides — never one the user created
  * there is no action that increases risk; raising limits or enabling live trading
    is done by the user in config, outside this module
"""

from __future__ import annotations

import logging
import math
import time as _time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .db import connect

log = logging.getLogger(__name__)

ACTIONS = ("pause_entries", "size_cap", "flatten")
SCOPES = ("global", "strategy", "symbol")
ACTORS = ("user", "agent", "rule")


class OverrideError(ValueError):
    pass


class OverridePermissionError(PermissionError):
    pass


def _iso(ts: datetime) -> str:
    return ts.isoformat(sep=" ", timespec="seconds")


@dataclass(frozen=True)
class Override:
    id: int
    created_at: datetime
    actor: str
    scope: str
    target: str
    action: str
    value: float | None
    expires_at: datetime | None
    reason: str
    status: str

    def applies(self, strategy: str, symbol: str) -> bool:
        if self.scope == "global":
            return True
        if self.scope == "strategy":
            return self.target == strategy
        return self.target.upper() == symbol.upper()

    def active_at(self, now: datetime) -> bool:
        return self.status == "active" and (self.expires_at is None or self.expires_at > now)

    def describe(self) -> str:
        what = f"size x{self.value:g}" if self.action == "size_cap" else self.action
        until = f" until {self.expires_at:%Y-%m-%d %H:%M}" if self.expires_at else " (no expiry)"
        return f"#{self.id} {self.scope}:{self.target} {what}{until} by {self.actor} — {self.reason}"


def _row(r) -> Override:
    return Override(
        id=r["id"], created_at=datetime.fromisoformat(r["created_at"]), actor=r["actor"],
        scope=r["scope"], target=r["target"], action=r["action"], value=r["value"],
        expires_at=datetime.fromisoformat(r["expires_at"]) if r["expires_at"] else None,
        reason=r["reason"], status=r["status"],
    )


class OverrideStore:
    def __init__(self, db_path: str | Path, agent_max_hours: float = 72.0):
        self.db_path = Path(db_path)
        self.agent_max_hours = agent_max_hours

    def add(self, actor: str, scope: str, target: str, action: str, reason: str,
            expires_at: datetime | None = None, value: float | None = None,
            now: datetime | None = None) -> Override:
        now = now or datetime.now()
        if actor not in ACTORS:
            raise OverrideError(f"actor must be one of {ACTORS}")
        if scope not in SCOPES:
            raise OverrideError(f"scope must be one of {SCOPES}")
        if action not in ACTIONS:
            raise OverrideError(f"action must be one of {ACTIONS} (no risk-increasing actions exist)")
        target = "*" if scope == "global" else (target or "").strip()
        if not target:
            raise OverrideError("target is required for strategy/symbol scope")
        if scope == "symbol":
            target = target.upper()
        if action == "size_cap":
            if value is None or not (0 < float(value) <= 1) or math.isnan(float(value)):
                raise OverrideError("size_cap value must be > 0 and <= 1 (it can only shrink size)")
            value = float(value)
        else:
            value = None
        reason = (reason or "").strip()
        if expires_at is not None and expires_at <= now:
            raise OverrideError("expires_at must be in the future")
        if actor in ("agent", "rule"):
            if len(reason) < 10:
                raise OverrideError("agent/rule overrides need a reason (>= 10 characters)")
            if expires_at is None:
                raise OverrideError("agent/rule overrides must have an expiry")
            if expires_at > now + timedelta(hours=self.agent_max_hours):
                raise OverrideError(f"agent/rule overrides may last at most {self.agent_max_hours:g}h")
        elif not reason:
            reason = "manual"

        with connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO overrides (created_at, actor, scope, target, action, value, expires_at,"
                " reason) VALUES (?,?,?,?,?,?,?,?)",
                (_iso(now), actor, scope, target, action, value,
                 _iso(expires_at) if expires_at else None, reason),
            )
            oid = cur.lastrowid
        ov = self.get(oid)
        log.warning("OVERRIDE ADDED %s", ov.describe())
        return ov

    def get(self, oid: int) -> Override:
        with connect(self.db_path) as conn:
            r = conn.execute("SELECT * FROM overrides WHERE id = ?", (oid,)).fetchone()
        if r is None:
            raise OverrideError(f"override #{oid} not found")
        return _row(r)

    def revoke(self, oid: int, actor: str, reason: str, now: datetime | None = None) -> Override:
        now = now or datetime.now()
        ov = self.get(oid)
        if ov.status != "active":
            raise OverrideError(f"override #{oid} is already {ov.status}")
        if actor in ("agent", "rule") and ov.actor == "user":
            raise OverridePermissionError(
                f"override #{oid} was set by the user; only the user can lift it")
        with connect(self.db_path) as conn:
            conn.execute(
                "UPDATE overrides SET status='revoked', revoked_at=?, revoked_by=?, revoke_reason=?"
                " WHERE id=?", (_iso(now), actor, reason or "", oid))
        log.warning("OVERRIDE REVOKED #%d by %s: %s", oid, actor, reason)
        return self.get(oid)

    def active(self, now: datetime | None = None) -> list[Override]:
        now = now or datetime.now()
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM overrides WHERE status='active' AND (expires_at IS NULL OR expires_at > ?)"
                " ORDER BY id", (_iso(now),)).fetchall()
        return [_row(r) for r in rows]

    def history(self, limit: int = 50) -> list[Override]:
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM overrides ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]


@dataclass(frozen=True)
class EntryDecision:
    allowed: bool
    size_multiplier: float = 1.0
    reasons: tuple[str, ...] = ()


class OverrideView:
    """What the engine asks before entering / while holding. Cached, re-read periodically.

    A failure to read the database fails SAFE: entries are blocked until it can be read.
    """

    def __init__(self, store: OverrideStore, refresh_seconds: float = 5.0):
        self.store = store
        self.refresh_seconds = refresh_seconds
        self._cache: list[Override] = []
        self._loaded_at = -math.inf
        self._error: str | None = None

    def _overrides(self, now: datetime) -> list[Override]:
        mono = _time.monotonic()
        if mono - self._loaded_at >= self.refresh_seconds:
            try:
                self._cache = self.store.active(now)
                self._error = None
            except Exception as exc:  # noqa: BLE001
                self._error = f"override store unreadable: {exc}"
                log.error(self._error)
            self._loaded_at = mono
        return [o for o in self._cache if o.active_at(now)]

    def refresh(self) -> None:
        self._loaded_at = -math.inf

    def entry_decision(self, now: datetime, strategy: str, symbol: str) -> EntryDecision:
        ovs = [o for o in self._overrides(now) if o.applies(strategy, symbol)]
        if self._error:
            return EntryDecision(False, 0.0, (self._error,))
        blocking = [o for o in ovs if o.action in ("pause_entries", "flatten")]
        if blocking:
            return EntryDecision(False, 0.0, tuple(o.describe() for o in blocking))
        caps = [o for o in ovs if o.action == "size_cap"]
        mult = min((o.value for o in caps), default=1.0)
        return EntryDecision(True, mult, tuple(o.describe() for o in caps))

    def flatten_reason(self, now: datetime, strategy: str, symbol: str) -> str | None:
        for o in self._overrides(now):
            if o.action == "flatten" and o.applies(strategy, symbol):
                return o.describe()
        return None
