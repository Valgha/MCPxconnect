"""Tick-driven runner for paper trading (live ticks) and replay (recorded ticks).

Per tick: record it -> update broker price -> build candles -> on candle close run the
strategy (engine.on_bar) -> execute any new signal at this tick's price -> tick-level
stop-loss / target / square-off (engine.on_tick).

Single strategy (the original mode): one engine per symbol sharing one RiskManager; slots
are keyed by symbol.

Several strategies (forward testing, `strategies=[StrategySpec, ...]`): every strategy
trades independently — its own candle size, capital, risk limits, simulated broker and
journal run — so their results can be compared fairly. Slots are keyed "<id>|<symbol>".
All strategies share the kill switch.
"""

from __future__ import annotations

import logging
import queue
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, time
from typing import Any

import pandas as pd

from ..backtest.runner import compute_metrics
from ..broker.mock import MockBroker
from ..config import Settings
from ..feed.candles import Candle, CandleBuilder
from ..feed.recorder import TickRecorder
from ..models import Instrument, Tick
from ..monitor.status import StatusWriter
from ..risk.kill_switch import KillSwitch
from ..risk.manager import RiskManager
from ..storage.journal import Journal, NullJournal
from ..strategies.base import Strategy
from ..strategies.registry import create_strategy
from .engine import TradingEngine

log = logging.getLogger(__name__)

SAVE_EVERY = 10.0        # seconds between saves of an open trade that hasn't changed

SECONDS_TO_INTERVAL = {60: "ONE_MINUTE", 180: "THREE_MINUTE", 300: "FIVE_MINUTE",
                       600: "TEN_MINUTE", 900: "FIFTEEN_MINUTE", 1800: "THIRTY_MINUTE",
                       3600: "ONE_HOUR"}


@dataclass(frozen=True)
class StrategySpec:
    id: str
    name: str
    params: dict = field(default_factory=dict)
    capital: float | None = None
    risk: dict = field(default_factory=dict)      # RiskConfig overrides
    note: str = ""


@dataclass
class _Book:
    """Everything one strategy owns."""
    spec: StrategySpec
    settings: Settings
    risk: RiskManager
    broker: MockBroker
    journal: Journal
    run_id: str | None = None
    label: str = ""


@dataclass
class _Slot:
    instrument: Instrument
    strategy: Strategy
    engine: TradingEngine
    builder: CandleBuilder
    book: _Book
    window: int = 200
    candles: list[dict] = field(default_factory=list)
    index: list[datetime] = field(default_factory=list)
    last_price: float | None = None
    last_ts: datetime | None = None
    saved: tuple | None = None                    # what save_open last wrote
    saved_at: datetime | None = None

    def reset(self) -> None:
        """Forget all prices (after settling a trade from an earlier day)."""
        self.candles.clear()
        self.index.clear()
        self.builder = CandleBuilder(self.builder.seconds, self.builder.anchor)
        self.last_price = self.last_ts = None
        self.engine.clear_cooldown()


def _anchor(settings: Settings) -> int:
    t = settings.session.market_open
    return t.hour * 3600 + t.minute * 60


class LiveRunner:
    def __init__(
        self,
        settings: Settings,
        strategy_name: str | None,
        strategy_params: dict[str, Any] | None,
        instruments: list[Instrument],
        broker: MockBroker | None,
        kill_switch: KillSwitch,
        journal: Journal | None = None,
        recorder: TickRecorder | None = None,
        status_writer: StatusWriter | None = None,
        mode: str = "paper",
        run_id: str | None = None,
        overrides=None,
        strategies: list[StrategySpec] | None = None,
        journal_factory: Callable[[StrategySpec], tuple[Journal, str | None]] | None = None,
    ):
        if not instruments:
            raise ValueError("No instruments to trade")
        self.overrides = overrides
        self.status_writer = status_writer
        self.mode = mode
        self.feed_state = "replay" if mode == "replay" else "starting"
        self.kill_switch = kill_switch
        self.settings = settings
        self.recorder = recorder
        self.instruments = {i.symbol: i for i in instruments}
        self.multi = strategies is not None
        if strategies is None:
            if not strategy_name:
                raise ValueError("Give a strategy name or a list of StrategySpec")
            strategies = [StrategySpec(strategy_name, strategy_name, dict(strategy_params or {}))]
        if len({s.id for s in strategies}) != len(strategies):
            raise ValueError("Strategy ids must be unique")
        self.strategy_name = strategy_name or ",".join(s.id for s in strategies)

        self.books: dict[str, _Book] = {}
        for spec in strategies:
            s = settings
            if spec.capital is not None or spec.risk:
                s = replace(settings, capital=spec.capital or settings.capital,
                            risk=replace(settings.risk, **spec.risk))
            if self.multi:
                jr, rid = journal_factory(spec) if journal_factory else (NullJournal(), None)
                bk = MockBroker(s.costs)
            else:
                jr, rid, bk = journal or NullJournal(), run_id, broker or MockBroker(s.costs)
            probe = create_strategy(spec.name, spec.params)
            self.books[spec.id] = _Book(spec, s, RiskManager(s.risk, s.capital, kill_switch), bk, jr, rid,
                                        getattr(probe, "label", spec.name))
        self.run_id = run_id if not self.multi else None
        self.resume_open = False        # True: save open trades; after a dead feed leave them for the next session
        self.ended_early = False

        self.slots: dict[str, _Slot] = {}
        self.slots_by_symbol: dict[str, list[_Slot]] = {}
        self.token_map: dict[str, str] = {}
        anchor = _anchor(settings)
        for book in self.books.values():
            for inst in instruments:
                strategy = create_strategy(book.spec.name, book.spec.params)
                engine = TradingEngine(book.broker, strategy, book.risk, book.settings, inst,
                                       journal=book.journal, overrides=overrides)
                engine.tick_driven = True
                seconds = strategy.candle_seconds or settings.feed.candle_seconds
                slot = _Slot(inst, strategy, engine, CandleBuilder(seconds, anchor), book,
                             window=strategy.history_bars)
                key = f"{book.spec.id}|{inst.symbol}" if self.multi else inst.symbol
                self.slots[key] = slot
                self.slots_by_symbol.setdefault(inst.symbol, []).append(slot)
                self.token_map[inst.token] = inst.symbol

    # ---- warm-up -------------------------------------------------------
    def preload_history(self, symbol: str, candles: pd.DataFrame, now: datetime | None = None,
                        slots: list[_Slot] | None = None) -> None:
        """Seed indicators from history (any candle size that divides each strategy's size).
        The current (unfinished) candle is started from its minutes so far, so that a session starting
        in the middle of a candle still gets that candle's true open, high and low."""
        from ..scalp.data import resample

        base = candles.sort_index()
        if len(base) > 1:
            base_sec = int(pd.Series(base.index).diff().dropna().dt.total_seconds().mode().iloc[0])
        else:
            base_sec = 60
        for slot in self.slots_by_symbol.get(symbol, []) if slots is None else slots:
            sec = slot.builder.seconds
            if sec % 60 or sec % base_sec:
                log.info("%s %s: can't build %ss candles from %ss history; warming up live",
                         slot.book.spec.id, symbol, sec, base_sec)
                continue
            df = base if sec == base_sec else resample(base, sec // 60)
            if now is not None:
                start = slot.builder.bucket_start(now)
                df = df[df.index < start]
                part = base[(base.index >= start) & (base.index <= now)]
                if sec > base_sec and len(part):
                    slot.builder.current = Candle(
                        start, float(part["open"].iloc[0]), float(part["high"].max()), float(part["low"].min()),
                        float(part["close"].iloc[-1]), int(part["volume"].sum()), len(part))
            tail = df.tail(slot.window)
            for ts, row in tail.iterrows():
                slot.candles.append({k: float(row[k]) for k in ("open", "high", "low", "close", "volume")})
                slot.index.append(ts.to_pydatetime())
            log.info("%s %s: preloaded %d x %ss candles", slot.book.spec.id, symbol, len(tail), sec)

    def restore_day(self, strategy_id: str, trades: list[tuple[float, int]], now: datetime) -> None:
        """A restart must not hand a strategy a fresh set of daily limits."""
        if not trades:
            return
        book = self.books[strategy_id]
        book.risk.restore_day(now, [net for net, _ in trades])
        for slot in self._book_slots(book):
            slot.engine.restore_day(now, trades)
        log.info("%s: %d trade(s) from earlier today count towards its limits (net %.2f)", strategy_id,
                 len(trades), sum(net for net, _ in trades))

    # ---- tick processing -----------------------------------------------
    def on_feed_tick(self, tick: Tick) -> None:
        # On connecting, the feed sends the last known price (yesterday's before the open) and pre-open
        # prices. Neither belongs in a candle.
        if tick.ts.time() < self.settings.session.market_open or tick.ts.date() != datetime.now().date():
            return
        symbol = self.token_map.get(tick.token)
        if symbol is not None:
            self.process_tick(symbol, tick)

    def process_tick(self, symbol: str, tick: Tick) -> None:
        if self.recorder is not None:
            self.recorder.write(symbol, tick)
        for slot in self.slots_by_symbol[symbol]:
            slot.book.broker.set_ltp(symbol, tick.ltp)
            slot.last_price, slot.last_ts = tick.ltp, tick.ts
            for candle in slot.builder.on_tick(tick):
                self._on_candle(slot, candle)
            if slot.engine.has_pending:
                slot.engine.execute_pending(tick.ts, tick.ltp)
            slot.engine.on_tick(tick.ts, tick.ltp)
            self.save_open(slot, tick.ts)
        self.publish_status()

    def flush_idle(self, now: datetime) -> None:
        """Close candles whose time is up even if no new tick arrived (quiet markets)."""
        for slot in self.slots.values():
            candle = slot.builder.flush(now, grace_seconds=2.0)
            if candle is not None:
                self._on_candle(slot, candle)
                if slot.engine.has_pending and slot.last_price is not None:
                    slot.engine.execute_pending(now, slot.last_price)
                self.save_open(slot, now)

    def save_open(self, slot: _Slot, seen_at: datetime, force: bool = False) -> None:
        """Keep the open trade on disk, so that a crash can't lose it. Closing it removes it (Journal.on_trade)."""
        pos = slot.engine.position
        if not self.resume_open or pos is None:
            return
        state = (pos.entry_time, pos.stop_loss, pos.bars_held)
        if force or state != slot.saved or (seen_at - slot.saved_at).total_seconds() >= SAVE_EVERY:
            slot.book.journal.save_open(pos, seen_at)
            slot.saved, slot.saved_at = state, seen_at

    def _on_candle(self, slot: _Slot, candle: Candle) -> None:
        slot.candles.append(candle.as_dict())
        slot.index.append(candle.start)
        if len(slot.candles) > slot.window:
            del slot.candles[: len(slot.candles) - slot.window]
            del slot.index[: len(slot.index) - slot.window]
        df = pd.DataFrame(slot.candles, index=pd.DatetimeIndex(slot.index))
        bar = slot.strategy.prepare(df).iloc[-1]
        slot.engine.on_bar(candle.start, bar, signals_enabled=len(df) > slot.strategy.warmup)
        slot.book.journal.on_equity(candle.start, self.book_equity(slot.book))

    # ---- live status ---------------------------------------------------
    def _book_slots(self, book: _Book) -> list[_Slot]:
        return [s for s in self.slots.values() if s.book is book]

    def book_slot(self, strategy_id: str, symbol: str | None = None) -> _Slot:
        slots = self._book_slots(self.books[strategy_id])
        return next(s for s in slots if symbol is None or s.instrument.symbol == symbol)

    def book_equity(self, book: _Book) -> float:
        total = book.settings.capital
        for slot in self._book_slots(book):
            total += slot.engine.realized_pnl
            if slot.engine.position is not None and slot.last_price is not None:
                total += slot.engine.position.unrealized_pnl(slot.last_price)
        return total

    def snapshot(self) -> dict:
        symbols = []
        for slot in self.slots.values():
            pos = slot.engine.position
            position = None
            if pos is not None:
                position = {
                    "direction": "LONG" if pos.side > 0 else "SHORT",
                    "quantity": pos.quantity,
                    "entry_price": pos.entry_price,
                    "entry_time": pos.entry_time,
                    "stop_loss": round(pos.stop_loss, 2) if pos.stop_loss is not None else None,
                    "target": round(pos.target, 2) if pos.target is not None else None,
                    "unrealized_pnl": round(pos.unrealized_pnl(slot.last_price), 2)
                    if slot.last_price is not None else None,
                }
            symbols.append({
                "symbol": slot.instrument.symbol,
                "strategy": slot.book.spec.id,
                "last_price": slot.last_price,
                "last_tick_at": slot.last_ts,
                "candles": len(slot.candles),
                "realized_pnl": round(slot.engine.realized_pnl, 2),
                "trades": len(slot.engine.trades),
                "position": position,
            })
        open_pnl = sum(s["position"]["unrealized_pnl"] or 0 for s in symbols if s["position"])

        books = []
        for book in self.books.values():
            trades = [t for s in self._book_slots(book) for t in s.engine.trades]
            net = [t.net_pnl for t in trades]
            gross_win = sum(t.gross_pnl for t in trades if t.gross_pnl > 0)
            charges = sum(t.charges for t in trades)
            books.append({
                "id": book.spec.id,
                "label": book.label,
                "run_id": book.run_id,
                "trades": len(trades),
                "net_pnl": round(sum(net), 2),
                "gross_pnl": round(sum(t.gross_pnl for t in trades), 2),
                "charges": round(charges, 2),
                "broker_share_pct": round(charges / gross_win * 100, 1) if gross_win > 0 else None,
                "win_rate_pct": round(sum(p > 0 for p in net) / len(net) * 100, 1) if net else None,
                "expectancy": round(sum(net) / len(net), 2) if net else None,
                "open_positions": sum(1 for s in self._book_slots(book) if s.engine.position),
                "equity": round(self.book_equity(book), 2),
                "realized_pnl_today": round(book.risk.realized_pnl_today, 2),
            })

        risks = [b.risk for b in self.books.values()]
        n = len(risks)
        first = next(iter(self.books.values()))
        cfg = first.settings.risk
        return {
            "updated_at": datetime.now(),
            "mode": self.mode,
            "run_id": first.run_id,
            "run_ids": [b.run_id for b in self.books.values() if b.run_id],
            "strategy": self.strategy_name,
            "feed": self.feed_state,
            "kill_switch": {"active": self.kill_switch.active, "reason": self.kill_switch.reason},
            "capital": sum(b.settings.capital for b in self.books.values()),
            "equity": round(self.total_equity(), 2),
            "open_pnl": round(open_pnl, 2),
            "risk": {
                "realized_pnl_today": round(sum(r.realized_pnl_today for r in risks), 2),
                "trades_today": sum(r.trades_today for r in risks),
                "open_positions": sum(r.open_positions for r in risks),
                "max_daily_loss": cfg.max_daily_loss * n,
                "max_trades_per_day": cfg.max_trades_per_day * n,
                "max_open_positions": cfg.max_open_positions * n,
                "daily_loss_reached": any(r.daily_loss_reached() for r in risks),
            },
            "symbols": symbols,
            "strategies": books,
            "overrides": self._override_summary(),
        }

    def _override_summary(self) -> list[str]:
        if self.overrides is None:
            return []
        try:
            return [o.describe() for o in self.overrides.store.active()]
        except Exception:  # noqa: BLE001 — status must never crash trading
            return ["override store unreadable"]

    def publish_status(self, force: bool = False) -> None:
        if self.status_writer is not None:
            self.status_writer.maybe_write(self.snapshot, force=force)

    # ---- results -------------------------------------------------------
    @property
    def risk(self) -> RiskManager:
        """Single-strategy mode: the shared RiskManager."""
        return next(iter(self.books.values())).risk

    def total_equity(self) -> float:
        return sum(self.book_equity(b) for b in self.books.values())

    def all_trades(self, book: _Book | None = None):
        slots = self._book_slots(book) if book is not None else self.slots.values()
        trades = [t for s in slots for t in s.engine.trades]
        return sorted(trades, key=lambda t: t.exit_time)

    def _metrics(self, trades, capital: float) -> dict:
        running = capital
        points = [(trades[0].entry_time, running)] if trades else []
        for t in trades:
            running += t.net_pnl
            points.append((t.exit_time, running))
        equity = pd.Series([p[1] for p in points], index=pd.DatetimeIndex([p[0] for p in points]),
                           dtype=float)
        return compute_metrics(trades, equity, capital)

    def finish(self) -> dict:
        for slot in self.slots.values():
            if self.resume_open and self.ended_early:
                if slot.engine.position is not None:
                    log.warning("%s: leaving the open trade for the next session to pick up", slot.book.spec.id)
                continue                # the last price seen may be hours old: don't close on it
            candle = slot.builder.flush(None)
            if candle is not None:
                self._on_candle(slot, candle)
            if slot.last_ts is not None and slot.last_price is not None:
                slot.engine.finish(slot.last_ts, slot.last_price)
        if self.recorder is not None:
            self.recorder.close()
        self.feed_state = "stopped"
        self.publish_status(force=True)
        self.strategy_metrics = {b.spec.id: self._metrics(self.all_trades(b), b.settings.capital)
                                 for b in self.books.values()}
        capital = sum(b.settings.capital for b in self.books.values())
        return self._metrics(self.all_trades(), capital)

    # ---- drivers -------------------------------------------------------
    def run_replay(self, source, speed: float | None = None) -> dict:
        """Replay ticks. `speed` = N x real time (e.g. 60), None = as fast as possible."""
        import time as _time

        self.feed_state = "replay"
        prev = None
        try:
            for symbol, tick in source:
                if symbol not in self.slots_by_symbol:
                    continue
                if speed and prev is not None:
                    gap = (tick.ts - prev).total_seconds() / speed
                    if gap > 0:
                        _time.sleep(min(gap, 1.0))
                prev = tick.ts
                self.process_tick(symbol, tick)
        except KeyboardInterrupt:
            log.warning("Replay stopped by user")
        return self.finish()

    def run_live(self, feed, stop_at: time, poll_seconds: float = 0.5,
                 max_disconnected_seconds: float = 120.0, max_silent_seconds: float = 120.0) -> dict:
        """Stops at `stop_at`, on Ctrl+C, or after the feed has been down for
        `max_disconnected_seconds` or has sent no price for `max_silent_seconds` during market hours,
        whatever it says about its connection (then `ended_early` is True so a scheduler can restart)."""
        q: queue.Queue[Tick] = queue.Queue()
        feed.start(q.put)
        log.info("Paper trading started; stops at %s (Ctrl+C to stop earlier)", stop_at)
        self.ended_early = self.stopped_by_user = False
        down_since = datetime.now()
        last_tick = datetime.now()
        try:
            while True:
                try:
                    tick = q.get(timeout=poll_seconds)
                    last_tick = datetime.now()
                    self.on_feed_tick(tick)
                    while True:  # drain backlog
                        self.on_feed_tick(q.get_nowait())
                except queue.Empty:
                    pass
                now = datetime.now()
                self.flush_idle(now)
                connected = getattr(feed, "connected", None)
                if connected is not None:
                    up = connected.is_set()
                    self.feed_state = "connected" if up else "disconnected"
                    if up:
                        down_since = None
                    elif down_since is None:
                        down_since = now
                    elif (now - down_since).total_seconds() > max_disconnected_seconds:
                        log.error("Feed down for over %.0fs; ending session", max_disconnected_seconds)
                        self.ended_early = True
                        break
                    quiet_from = max(last_tick, datetime.combine(now.date(), self.settings.session.market_open))
                    if (now - quiet_from).total_seconds() > max_silent_seconds:
                        log.error("No prices for over %.0fs although the feed looks %s; ending session",
                                  max_silent_seconds, self.feed_state)
                        self.feed_state = "disconnected"
                        self.ended_early = True
                        break
                self.publish_status()
                if now.time() >= stop_at:
                    log.info("Session end reached")
                    break
        except KeyboardInterrupt:
            log.warning("Stopped by user")
            self.stopped_by_user = True
        finally:
            feed.stop()
        return self.finish()
