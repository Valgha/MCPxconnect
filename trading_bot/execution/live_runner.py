"""Tick-driven runner for paper trading (live ticks) and replay (recorded ticks).

Per tick: record it -> update broker price -> build candles -> on candle close run the
strategy (engine.on_bar) -> execute any new signal at this tick's price -> tick-level
stop-loss / target / square-off (engine.on_tick).

One engine per symbol, all sharing one RiskManager so account-wide limits hold.
"""

from __future__ import annotations

import logging
import queue
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Any

import pandas as pd

from ..backtest.runner import compute_metrics
from ..broker.mock import MockBroker
from ..config import Settings
from ..feed.candles import Candle, CandleBuilder
from ..feed.recorder import TickRecorder
from ..models import Instrument, Tick
from ..risk.kill_switch import KillSwitch
from ..risk.manager import RiskManager
from ..storage.journal import Journal, NullJournal
from ..strategies.base import Strategy
from ..strategies.registry import create_strategy
from .engine import TradingEngine

log = logging.getLogger(__name__)

SECONDS_TO_INTERVAL = {60: "ONE_MINUTE", 180: "THREE_MINUTE", 300: "FIVE_MINUTE",
                       600: "TEN_MINUTE", 900: "FIFTEEN_MINUTE", 1800: "THIRTY_MINUTE",
                       3600: "ONE_HOUR"}


@dataclass
class _Slot:
    instrument: Instrument
    strategy: Strategy
    engine: TradingEngine
    builder: CandleBuilder
    candles: list[dict] = field(default_factory=list)
    index: list[datetime] = field(default_factory=list)
    last_price: float | None = None
    last_ts: datetime | None = None


class LiveRunner:
    def __init__(
        self,
        settings: Settings,
        strategy_name: str,
        strategy_params: dict[str, Any],
        instruments: list[Instrument],
        broker: MockBroker,
        kill_switch: KillSwitch,
        journal: Journal | None = None,
        recorder: TickRecorder | None = None,
    ):
        if not instruments:
            raise ValueError("No instruments to trade")
        self.settings = settings
        self.broker = broker
        self.journal: Journal = journal or NullJournal()
        self.recorder = recorder
        self.risk = RiskManager(settings.risk, settings.capital, kill_switch)
        self.slots: dict[str, _Slot] = {}
        self.token_map: dict[str, str] = {}
        for inst in instruments:
            strategy = create_strategy(strategy_name, strategy_params)
            engine = TradingEngine(broker, strategy, self.risk, settings, inst, journal=self.journal)
            self.slots[inst.symbol] = _Slot(inst, strategy, engine,
                                            CandleBuilder(settings.feed.candle_seconds))
            self.token_map[inst.token] = inst.symbol
        first = next(iter(self.slots.values())).strategy
        self._window = max(200, first.warmup * 5)

    # ---- warm-up -------------------------------------------------------
    def preload_history(self, symbol: str, candles: pd.DataFrame) -> None:
        slot = self.slots[symbol]
        tail = candles.sort_index().tail(self._window)
        for ts, row in tail.iterrows():
            slot.candles.append({k: float(row[k]) for k in ("open", "high", "low", "close", "volume")})
            slot.index.append(ts.to_pydatetime())
        log.info("%s: preloaded %d candles", symbol, len(tail))

    # ---- tick processing -----------------------------------------------
    def on_feed_tick(self, tick: Tick) -> None:
        symbol = self.token_map.get(tick.token)
        if symbol is not None:
            self.process_tick(symbol, tick)

    def process_tick(self, symbol: str, tick: Tick) -> None:
        slot = self.slots[symbol]
        if self.recorder is not None:
            self.recorder.write(symbol, tick)
        self.broker.set_ltp(symbol, tick.ltp)
        slot.last_price, slot.last_ts = tick.ltp, tick.ts

        closed = slot.builder.on_tick(tick)
        for candle in closed:
            self._on_candle(slot, candle)
        if slot.engine.has_pending:
            slot.engine.execute_pending(tick.ts, tick.ltp)
        slot.engine.on_tick(tick.ts, tick.ltp)

    def flush_idle(self, now: datetime) -> None:
        """Close candles whose time is up even if no new tick arrived (quiet markets)."""
        for slot in self.slots.values():
            candle = slot.builder.flush(now, grace_seconds=2.0)
            if candle is not None:
                self._on_candle(slot, candle)
                if slot.engine.has_pending and slot.last_price is not None:
                    slot.engine.execute_pending(now, slot.last_price)

    def _on_candle(self, slot: _Slot, candle: Candle) -> None:
        slot.candles.append(candle.as_dict())
        slot.index.append(candle.start)
        if len(slot.candles) > self._window:
            del slot.candles[: len(slot.candles) - self._window]
            del slot.index[: len(slot.index) - self._window]
        df = pd.DataFrame(slot.candles, index=pd.DatetimeIndex(slot.index))
        bar = slot.strategy.prepare(df).iloc[-1]
        slot.engine.on_bar(candle.start, bar, signals_enabled=len(df) > slot.strategy.warmup)
        self.journal.on_equity(candle.start, self.total_equity())

    # ---- results -------------------------------------------------------
    def total_equity(self) -> float:
        total = self.settings.capital
        for slot in self.slots.values():
            total += slot.engine.realized_pnl
            if slot.engine.position is not None and slot.last_price is not None:
                total += slot.engine.position.unrealized_pnl(slot.last_price)
        return total

    def all_trades(self):
        trades = [t for s in self.slots.values() for t in s.engine.trades]
        return sorted(trades, key=lambda t: t.exit_time)

    def finish(self) -> dict:
        for slot in self.slots.values():
            candle = slot.builder.flush(None)
            if candle is not None:
                self._on_candle(slot, candle)
            if slot.last_ts is not None and slot.last_price is not None:
                slot.engine.finish(slot.last_ts, slot.last_price)
        if self.recorder is not None:
            self.recorder.close()
        trades = self.all_trades()
        running = self.settings.capital
        points = [(trades[0].entry_time, running)] if trades else []
        for t in trades:
            running += t.net_pnl
            points.append((t.exit_time, running))
        equity = pd.Series([p[1] for p in points], index=pd.DatetimeIndex([p[0] for p in points]),
                           dtype=float)
        return compute_metrics(trades, equity, self.settings.capital)

    # ---- drivers -------------------------------------------------------
    def run_replay(self, source) -> dict:
        for symbol, tick in source:
            if symbol in self.slots:
                self.process_tick(symbol, tick)
        return self.finish()

    def run_live(self, feed, stop_at: time, poll_seconds: float = 0.5) -> dict:
        q: queue.Queue[Tick] = queue.Queue()
        feed.start(q.put)
        log.info("Paper trading started; stops at %s (Ctrl+C to stop earlier)", stop_at)
        try:
            while True:
                try:
                    tick = q.get(timeout=poll_seconds)
                    self.on_feed_tick(tick)
                    while True:  # drain backlog
                        self.on_feed_tick(q.get_nowait())
                except queue.Empty:
                    pass
                now = datetime.now()
                self.flush_idle(now)
                if now.time() >= stop_at:
                    log.info("Session end reached")
                    break
        except KeyboardInterrupt:
            log.warning("Stopped by user")
        finally:
            feed.stop()
        return self.finish()
