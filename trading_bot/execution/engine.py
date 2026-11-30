"""Single-instrument trading engine, fed one closed candle at a time.

Per candle, in order:
  1. execute the signal produced on the previous candle, at this candle's open
  2. intraday square-off once `square_off_at` is reached
  3. stop-loss / target checks against this candle's high/low (stop checked first)
  4. daily-loss check on realized + open P&L
  5. ask the strategy for a new signal (acted on at the next candle)

The same engine runs backtests (MockBroker + historical candles), paper trading
(MockBroker + live candles) and live trading (AngelOneBroker).

With live ticks the runner additionally calls:
  * `execute_pending(ts, price)` on the first tick after a candle closes, so signals fill
    immediately rather than a candle late (equivalent to "next candle's open"), and
  * `on_tick(ts, price)` on every tick, so stop-loss / target / square-off react at tick
    speed — important for scalping.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from ..broker.base import Broker
from ..config import Settings
from ..models import (
    Instrument,
    OrderRequest,
    OrderStatus,
    Position,
    Side,
    Signal,
    SignalAction,
    Trade,
)
from ..risk.manager import RiskManager
from ..storage.journal import Journal, NullJournal
from ..strategies.base import Strategy

log = logging.getLogger(__name__)


class TradingEngine:
    def __init__(
        self,
        broker: Broker,
        strategy: Strategy,
        risk: RiskManager,
        settings: Settings,
        instrument: Instrument,
        journal: Journal | None = None,
        overrides=None,
    ):
        """`overrides`: optional supervisor view with entry_decision()/flatten_reason()
        (trading_bot.supervisor.overrides.OverrideView). None = no supervisor (backtests)."""
        self.journal: Journal = journal or NullJournal()
        self.overrides = overrides
        self.broker = broker
        self.strategy = strategy
        self.risk = risk
        self.settings = settings
        self.instrument = instrument
        self.position: Position | None = None
        self.trades: list[Trade] = []
        self.equity_curve: list[tuple[datetime, float]] = []
        self.realized_pnl = 0.0
        self._pending: Signal | None = None
        self._intraday = settings.product == "INTRADAY"

    # ---- main loop -----------------------------------------------------
    def on_bar(self, ts: datetime, bar: pd.Series, signals_enabled: bool = True) -> None:
        self.risk.roll_day(ts)
        o, h, l, c = (float(bar[k]) for k in ("open", "high", "low", "close"))
        session = self.settings.session
        past_square_off = self._intraday and ts.time() >= session.square_off_at

        self.execute_pending(ts, o)
        self._check_flatten(ts, o)

        if self.position is not None and past_square_off:
            self._exit(ts, o, "square_off")

        if self.position is not None:
            self._check_exit_levels(ts, o, h, l)

        if self.position is not None and self.risk.daily_loss_reached(self.position.unrealized_pnl(c)):
            self._exit(ts, c, "daily_loss_limit")

        if signals_enabled and not past_square_off:
            side = self.position.side if self.position else 0
            self._pending = self.strategy.on_bar(bar, side)
            if self._pending is not None:
                self.journal.on_signal(ts, self.instrument.symbol, self._pending)

        self.equity_curve.append((ts, self.equity(c)))

    def equity(self, price: float) -> float:
        open_pnl = self.position.unrealized_pnl(price) if self.position else 0.0
        return self.risk.capital + self.realized_pnl + open_pnl

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def execute_pending(self, ts: datetime, price: float) -> None:
        if self._pending is not None:
            signal, self._pending = self._pending, None
            self._execute_signal(ts, signal, price)

    def on_tick(self, ts: datetime, price: float) -> None:
        """Tick-level exits: square-off, stop-loss/target, daily loss."""
        if self.position is None:
            return
        if self._intraday and ts.time() >= self.settings.session.square_off_at:
            self._exit(ts, price, "square_off")
            return
        self._check_flatten(ts, price)
        if self.position is None:
            return
        self._check_exit_levels(ts, price, price, price)
        if self.position is not None and self.risk.daily_loss_reached(
            self.position.unrealized_pnl(price)
        ):
            self._exit(ts, price, "daily_loss_limit")

    def finish(self, ts: datetime, last_price: float) -> None:
        """Close anything still open (end of backtest / shutdown)."""
        self._pending = None
        if self.position is not None:
            self._exit(ts, last_price, "end_of_data")

    # ---- actions -------------------------------------------------------
    def _check_flatten(self, ts: datetime, price: float) -> None:
        if self.position is None or self.overrides is None:
            return
        reason = self.overrides.flatten_reason(ts, self.strategy.name, self.instrument.symbol)
        if reason:
            self._pending = None
            self._exit(ts, price, f"supervisor_flatten: {reason}")

    def _execute_signal(self, ts: datetime, signal: Signal, price: float) -> None:
        if signal.action is SignalAction.EXIT:
            if self.position is not None:
                self._exit(ts, price, f"signal: {signal.reason}")
            return

        desired = 1 if signal.action is SignalAction.ENTER_LONG else -1
        if self.position is not None:
            if self.position.side == desired:
                return
            self._exit(ts, price, f"reverse: {signal.reason}")
            if self.position is not None:  # exit failed; don't stack a new position
                return
        self._enter(ts, desired, price, signal.reason)

    def _enter(self, ts: datetime, side: int, price: float, reason: str) -> None:
        if self._intraday and ts.time() >= self.settings.session.no_new_entries_after:
            log.debug("%s: skip entry after cutoff", ts)
            return
        decision = self.risk.can_enter(ts)
        if not decision.approved:
            log.info("%s: entry blocked: %s", ts, decision.reason)
            return
        size_mult = 1.0
        if self.overrides is not None:
            od = self.overrides.entry_decision(ts, self.strategy.name, self.instrument.symbol)
            if not od.allowed:
                log.info("%s: entry blocked by supervisor: %s", ts, "; ".join(od.reasons))
                return
            size_mult = od.size_multiplier

        stop, _ = self.strategy.exit_levels(side, price)
        qty = self.risk.position_size(price, stop, self.instrument.lot_size)
        if size_mult < 1.0:
            lot = max(1, self.instrument.lot_size)
            qty = (int(qty * size_mult) // lot) * lot
        if qty <= 0:
            log.info("%s: position size is 0, skipping", ts)
            return

        result = self._send(
            ts,
            OrderRequest(
                self.instrument,
                Side.BUY if side > 0 else Side.SELL,
                qty,
                product=self.settings.product,
                tag=reason,
            ),
            price,
        )
        if result.status is not OrderStatus.COMPLETE:
            log.warning("%s: entry order not filled (%s) %s", ts, result.status.value, result.message)
            return

        stop, target = self.strategy.exit_levels(side, result.avg_price)
        self.position = Position(
            instrument=self.instrument,
            side=side,
            quantity=result.filled_qty,
            entry_price=result.avg_price,
            entry_time=ts,
            stop_loss=stop,
            target=target,
            entry_charges=result.charges,
        )
        self.risk.record_entry(ts)
        log.info("%s ENTER %s %d @ %.2f (%s)", ts, "LONG" if side > 0 else "SHORT",
                 result.filled_qty, result.avg_price, reason)

    def _exit(self, ts: datetime, price: float, reason: str) -> None:
        pos = self.position
        if pos is None:
            return
        result = self._send(
            ts,
            OrderRequest(
                pos.instrument,
                Side.SELL if pos.side > 0 else Side.BUY,
                pos.quantity,
                product=self.settings.product,
                tag=reason,
            ),
            price,
        )
        if result.status is not OrderStatus.COMPLETE:
            log.error("%s: EXIT ORDER NOT FILLED (%s) %s — position still open",
                      ts, result.status.value, result.message)
            return

        trade = Trade(
            symbol=pos.instrument.symbol,
            direction="LONG" if pos.side > 0 else "SHORT",
            quantity=pos.quantity,
            entry_time=pos.entry_time,
            entry_price=pos.entry_price,
            exit_time=ts,
            exit_price=result.avg_price,
            exit_reason=reason,
            charges=round(pos.entry_charges + result.charges, 2),
        )
        self.trades.append(trade)
        self.journal.on_trade(trade)
        self.realized_pnl += trade.net_pnl
        self.position = None
        self.risk.record_exit(ts, trade.net_pnl)
        log.info("%s EXIT %s @ %.2f net %.2f (%s)", ts, trade.direction,
                 trade.exit_price, trade.net_pnl, reason)

    def _send(self, ts: datetime, request: OrderRequest, ref_price: float):
        result = self.broker.place_order(request, ref_price=ref_price)
        self.journal.on_order(ts, request, result, ref_price)
        return result

    def _check_exit_levels(self, ts: datetime, o: float, h: float, l: float) -> None:
        pos = self.position
        assert pos is not None
        if pos.side > 0:
            if pos.stop_loss is not None and l <= pos.stop_loss:
                self._exit(ts, min(o, pos.stop_loss), "stop_loss")
            elif pos.target is not None and h >= pos.target:
                self._exit(ts, max(o, pos.target), "target")
        else:
            if pos.stop_loss is not None and h >= pos.stop_loss:
                self._exit(ts, max(o, pos.stop_loss), "stop_loss")
            elif pos.target is not None and l <= pos.target:
                self._exit(ts, min(o, pos.target), "target")
