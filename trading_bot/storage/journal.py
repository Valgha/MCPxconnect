"""Persistence of runs, signals, orders, trades and equity to SQLite.

Every backtest, replay and paper/live session is a *run*. Dashboards (Metabase) and the
MCP server read from this database. Views `daily_pnl` and `run_summary` make common
questions one-line queries.

SQLite connections are used from a single thread (the runner's main loop).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ..models import Instrument, OrderRequest, OrderResult, Position, Signal, Trade

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    mode        TEXT NOT NULL,           -- backtest | backtest_oos | stress | replay | paper | live
    strategy    TEXT NOT NULL,
    params      TEXT NOT NULL,           -- JSON
    symbols     TEXT NOT NULL,
    data_from   TEXT,
    data_to     TEXT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    label       TEXT,
    metrics     TEXT                     -- JSON
);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    action TEXT NOT NULL, reason TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL, ts TEXT NOT NULL, symbol TEXT NOT NULL,
    side TEXT NOT NULL, quantity INTEGER NOT NULL, order_type TEXT, product TEXT,
    ref_price REAL, broker_order_id TEXT, status TEXT, filled_qty INTEGER,
    avg_price REAL, slippage REAL, charges REAL, tag TEXT, message TEXT
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL, symbol TEXT NOT NULL, direction TEXT NOT NULL,
    quantity INTEGER NOT NULL, entry_time TEXT NOT NULL, entry_price REAL NOT NULL,
    exit_time TEXT NOT NULL, exit_price REAL NOT NULL, exit_reason TEXT,
    gross_pnl REAL, charges REAL, net_pnl REAL, holding_seconds REAL
);
CREATE TABLE IF NOT EXISTS equity (
    run_id TEXT NOT NULL, ts TEXT NOT NULL, equity REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS open_trades (          -- trades open right now, for recovery after a crash
    run_id TEXT NOT NULL, symbol TEXT NOT NULL,
    seen_at TEXT NOT NULL,               -- prices up to here were handled
    position TEXT NOT NULL,              -- JSON
    PRIMARY KEY (run_id, symbol)
);
CREATE INDEX IF NOT EXISTS ix_trades_run ON trades(run_id, exit_time);
CREATE INDEX IF NOT EXISTS ix_orders_run ON orders(run_id, ts);
CREATE INDEX IF NOT EXISTS ix_equity_run ON equity(run_id, ts);

CREATE VIEW IF NOT EXISTS daily_pnl AS
SELECT run_id, symbol, date(exit_time) AS day,
       COUNT(*) AS trades,
       SUM(net_pnl) AS net_pnl, SUM(gross_pnl) AS gross_pnl, SUM(charges) AS charges,
       SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) AS wins
FROM trades GROUP BY run_id, symbol, date(exit_time);

CREATE VIEW IF NOT EXISTS run_summary AS
SELECT r.run_id, r.mode, r.strategy, r.symbols, r.label, r.started_at,
       COUNT(t.id) AS trades,
       ROUND(COALESCE(SUM(t.net_pnl), 0), 2) AS net_pnl,
       ROUND(COALESCE(SUM(t.charges), 0), 2) AS charges,
       ROUND(100.0 * SUM(CASE WHEN t.net_pnl > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(t.id), 0), 1)
           AS win_rate_pct,
       ROUND(AVG(t.net_pnl), 2) AS expectancy,
       ROUND(AVG(t.holding_seconds), 0) AS avg_hold_seconds
FROM runs r LEFT JOIN trades t ON t.run_id = r.run_id
GROUP BY r.run_id;

-- Analytics views (dashboards) -------------------------------------------
CREATE VIEW IF NOT EXISTS pnl_by_hour AS
SELECT run_id, CAST(strftime('%H', entry_time) AS INTEGER) AS entry_hour,
       COUNT(*) AS trades, ROUND(SUM(net_pnl), 2) AS net_pnl,
       ROUND(AVG(net_pnl), 2) AS expectancy,
       ROUND(100.0 * SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS win_rate_pct
FROM trades GROUP BY run_id, entry_hour;

CREATE VIEW IF NOT EXISTS pnl_by_symbol AS
SELECT run_id, symbol, COUNT(*) AS trades,
       ROUND(SUM(gross_pnl), 2) AS gross_pnl, ROUND(SUM(charges), 2) AS charges,
       ROUND(SUM(net_pnl), 2) AS net_pnl, ROUND(AVG(net_pnl), 2) AS expectancy,
       ROUND(100.0 * SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS win_rate_pct,
       ROUND(AVG(holding_seconds), 0) AS avg_hold_seconds
FROM trades GROUP BY run_id, symbol;

CREATE VIEW IF NOT EXISTS pnl_by_exit_reason AS
SELECT run_id,
       CASE WHEN instr(exit_reason, ':') > 0
            THEN substr(exit_reason, 1, instr(exit_reason, ':') - 1) ELSE exit_reason END AS exit_reason,
       COUNT(*) AS trades, ROUND(SUM(net_pnl), 2) AS net_pnl, ROUND(AVG(net_pnl), 2) AS avg_net_pnl
FROM trades GROUP BY 1, 2;

CREATE VIEW IF NOT EXISTS slippage_stats AS
SELECT run_id, symbol, side, COUNT(*) AS orders,
       ROUND(SUM(slippage), 2) AS total_slippage,
       ROUND(AVG(slippage), 4) AS avg_slippage_per_order,
       ROUND(10000.0 * SUM(slippage) / NULLIF(SUM(ref_price * filled_qty), 0), 2) AS slippage_bps
FROM orders WHERE status = 'COMPLETE' GROUP BY run_id, symbol, side;

CREATE VIEW IF NOT EXISTS run_costs AS
SELECT r.run_id, r.mode, r.strategy, r.label, r.started_at,
       COUNT(t.id) AS trades,
       ROUND(COALESCE(SUM(t.gross_pnl), 0), 2) AS gross_pnl,
       ROUND(COALESCE(SUM(t.charges), 0), 2) AS charges,
       ROUND(COALESCE(SUM(t.net_pnl), 0), 2) AS net_pnl,
       ROUND(100.0 * SUM(t.charges) / NULLIF(SUM(CASE WHEN t.gross_pnl > 0 THEN t.gross_pnl END), 0), 1)
           AS charges_pct_of_winning_gross,
       ROUND(SUM(t.charges) / NULLIF(COUNT(t.id), 0), 2) AS charges_per_trade
FROM runs r LEFT JOIN trades t ON t.run_id = r.run_id GROUP BY r.run_id;
"""


MIGRATIONS = [  # (table, column, type) added after the first release
    ("trades", "tags", "TEXT"),
]


def migrate(conn: sqlite3.Connection) -> None:
    for table, column, ctype in MIGRATIONS:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ctype}")
    conn.commit()


def new_run_id(mode: str) -> str:
    return f"{mode}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _iso(ts: datetime) -> str:
    return ts.isoformat(sep=" ", timespec="milliseconds" if ts.microsecond else "seconds")


class Journal(Protocol):
    def on_signal(self, ts: datetime, symbol: str, signal: Signal) -> None: ...
    def on_order(self, ts: datetime, request: OrderRequest, result: OrderResult,
                 ref_price: float | None) -> None: ...
    def on_trade(self, trade: Trade) -> None: ...
    def on_equity(self, ts: datetime, equity: float) -> None: ...


class NullJournal:
    def on_signal(self, ts, symbol, signal) -> None: pass
    def on_order(self, ts, request, result, ref_price) -> None: pass
    def on_trade(self, trade) -> None: pass
    def on_equity(self, ts, equity) -> None: pass


class SqliteJournal:
    def __init__(self, db_path: str | Path, run_id: str, autocommit_every: int = 1,
                 share_with: "SqliteJournal | None" = None):
        """`share_with`: reuse another journal's connection (several runs written from one
        process — separate connections would lock each other out)."""
        self.db_path = Path(db_path)
        self._owns_conn = share_with is None
        if share_with is not None:
            self.conn = share_with.conn
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path)
            self.conn.executescript(SCHEMA)
            migrate(self.conn)
        self.run_id = run_id
        self._pending_writes = 0
        self._autocommit_every = max(1, autocommit_every)

    # ---- run lifecycle -------------------------------------------------
    def start_run(self, mode: str, strategy: str, params: dict, symbols: list[str],
                  data_from: datetime | None = None, data_to: datetime | None = None,
                  label: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO runs (run_id, mode, strategy, params, symbols, data_from, data_to,"
            " started_at, label) VALUES (?,?,?,?,?,?,?,?,?)",
            (self.run_id, mode, strategy, json.dumps(params, default=str), ",".join(symbols),
             _iso(data_from) if data_from else None, _iso(data_to) if data_to else None,
             _iso(datetime.now()), label),
        )
        self.conn.commit()

    def end_run(self, metrics: dict | None = None) -> None:
        self.conn.execute(
            "UPDATE runs SET ended_at = ?, metrics = ? WHERE run_id = ?",
            (_iso(datetime.now()), json.dumps(metrics, default=str) if metrics else None,
             self.run_id),
        )
        self.conn.commit()

    def trades_today(self, label: str, strategy: str, now: datetime) -> list[tuple[float, int]]:
        """(net P&L, quantity) of today's paper trades in earlier sessions of this strategy under `label`."""
        return self.conn.execute(
            "SELECT t.net_pnl, t.quantity FROM trades t JOIN runs r ON r.run_id = t.run_id WHERE r.mode = 'paper'"
            " AND r.label = ? AND r.strategy = ? AND r.run_id <> ? AND substr(t.entry_time, 1, 10) = ? ORDER BY t.id",
            (label, strategy, self.run_id, now.date().isoformat())).fetchall()

    # ---- open trades (crash recovery) ----------------------------------
    def save_open(self, pos: Position, seen_at: datetime) -> None:
        self.conn.execute("INSERT OR REPLACE INTO open_trades (run_id, symbol, seen_at, position) VALUES (?,?,?,?)",
                          (self.run_id, pos.instrument.symbol, seen_at.isoformat(),
                           json.dumps(asdict(pos), default=str)))
        self.conn.commit()

    def adopt_open(self, run_id: str, pos: Position, seen_at: datetime) -> None:
        """This run takes over a trade that run `run_id` left open."""
        self.conn.execute("DELETE FROM open_trades WHERE run_id = ? AND symbol = ?", (run_id, pos.instrument.symbol))
        self.save_open(pos, seen_at)

    def open_trades(self, label: str, strategy: str) -> list[tuple[str, Position, datetime]]:
        """(run_id, trade, last seen) that earlier paper sessions of this strategy left open, oldest first."""
        rows = self.conn.execute(
            "SELECT o.run_id, o.position, o.seen_at FROM open_trades o JOIN runs r ON r.run_id = o.run_id"
            " WHERE r.mode = 'paper' AND r.label = ? AND r.strategy = ? AND o.run_id <> ? ORDER BY o.seen_at",
            (label, strategy, self.run_id)).fetchall()
        out = []
        for run_id, text, seen_at in rows:
            d = json.loads(text)
            d["instrument"] = Instrument(**d["instrument"])
            d["entry_time"] = datetime.fromisoformat(d["entry_time"])
            out.append((run_id, Position(**d), datetime.fromisoformat(seen_at)))
        return out

    def close(self) -> None:
        self.conn.commit()
        if self._owns_conn:
            self.conn.close()

    # ---- events --------------------------------------------------------
    def _wrote(self) -> None:
        self._pending_writes += 1
        if self._pending_writes >= self._autocommit_every:
            self.conn.commit()
            self._pending_writes = 0

    def on_signal(self, ts: datetime, symbol: str, signal: Signal) -> None:
        self.conn.execute(
            "INSERT INTO signals (run_id, ts, symbol, action, reason) VALUES (?,?,?,?,?)",
            (self.run_id, _iso(ts), symbol, signal.action.value, signal.reason),
        )
        self._wrote()

    def on_order(self, ts: datetime, request: OrderRequest, result: OrderResult,
                 ref_price: float | None) -> None:
        slippage = None
        if ref_price and result.avg_price:
            sign = 1 if request.side.value == "BUY" else -1
            slippage = round((result.avg_price - ref_price) * sign * result.filled_qty, 4)
        self.conn.execute(
            "INSERT INTO orders (run_id, ts, symbol, side, quantity, order_type, product,"
            " ref_price, broker_order_id, status, filled_qty, avg_price, slippage, charges,"
            " tag, message) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.run_id, _iso(ts), request.instrument.symbol, request.side.value,
             request.quantity, request.order_type.value, request.product, ref_price,
             result.order_id, result.status.value, result.filled_qty, result.avg_price,
             slippage, result.charges, request.tag, result.message),
        )
        self._wrote()

    def on_trade(self, trade: Trade) -> None:
        self.conn.execute(
            "INSERT INTO trades (run_id, symbol, direction, quantity, entry_time, entry_price,"
            " exit_time, exit_price, exit_reason, gross_pnl, charges, net_pnl, holding_seconds, tags)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.run_id, trade.symbol, trade.direction, trade.quantity,
             _iso(trade.entry_time), trade.entry_price, _iso(trade.exit_time),
             trade.exit_price, trade.exit_reason, round(trade.gross_pnl, 4), trade.charges,
             round(trade.net_pnl, 4), (trade.exit_time - trade.entry_time).total_seconds(),
             getattr(trade, "tags", "") or None),
        )
        # same transaction: a crash can't leave the trade both open and closed
        self.conn.execute("DELETE FROM open_trades WHERE run_id = ? AND symbol = ?", (self.run_id, trade.symbol))
        self._wrote()

    def on_equity(self, ts: datetime, equity: float) -> None:
        self.conn.execute("INSERT INTO equity (run_id, ts, equity) VALUES (?,?,?)",
                          (self.run_id, _iso(ts), round(equity, 2)))
        self._wrote()

    def write_equity_series(self, points: list[tuple[datetime, float]]) -> None:
        self.conn.executemany(
            "INSERT INTO equity (run_id, ts, equity) VALUES (?,?,?)",
            [(self.run_id, _iso(ts), round(v, 2)) for ts, v in points],
        )
        self.conn.commit()
