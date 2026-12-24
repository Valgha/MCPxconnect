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
        self._pending_bar: pd.Series | None = None
        self._pending_index: int | None = None
        self._pending_ts: datetime | None = None
        self._intraday = settings.product == "INTRADAY"
        self.rules = strategy.rules
        self._bar_index = -1            # index of the last candle passed to on_bar
        self._in_bar = False
        self._cooldown_until = -1       # signals from candles before this index can't enter
        self._day = None
        self._day_trades = 0
        self._day_points = 0.0          # net points per unit today (for daily_loss_limit_pct)
        self.tick_driven = False        # True: every price goes through on_tick, so on_bar needn't check stops
        self.entries_allowed = True     # False while missed prices are replayed (execution/recovery.py)

    # ---- main loop -----------------------------------------------------
    def on_bar(self, ts: datetime, bar: pd.Series, signals_enabled: bool = True) -> None:
        self._bar_index += 1
        self._in_bar = True
        self._roll_day(ts)
        self.risk.roll_day(ts)
        o, h, l, c = (float(bar[k]) for k in ("open", "high", "low", "close"))
        session = self.settings.session
        past_square_off = self._intraday and ts.time() >= session.square_off_at

        self.execute_pending(ts, o)
        self._check_flatten(ts, o)

        if self.position is not None and past_square_off:
            self._exit(ts, o, "square_off")

        # A finished live candle can hold prices from before the trade; its ticks were checked one by one.
        if self.position is not None and not self.tick_driven:
            self._check_exit_levels(ts, o, h, l)

        if self.position is not None and self.risk.daily_loss_reached(self.position.unrealized_pnl(c)):
            self._exit(ts, c, "daily_loss_limit")

        pos = self.position
        if pos is not None:                      # held through this candle
            pos.bars_held += 1
            if pos.trail_distance is not None:
                pos.best_close = c if pos.best_close is None else (
                    max(pos.best_close, c) if pos.side > 0 else min(pos.best_close, c))
                pos.stop_loss = pos.best_close - pos.side * pos.trail_distance

        if signals_enabled and not past_square_off:
            side = self.position.side if self.position else 0
            signal = self.strategy.on_bar(bar, side)
            self._set_pending(signal, bar, ts)
            if signal is not None:
                self.journal.on_signal(ts, self.instrument.symbol, signal)

        if pos is not None and self.position is pos and pos.max_bars and pos.bars_held >= pos.max_bars:
            self._set_pending(Signal(SignalAction.EXIT, "time_stop"), bar, ts)

        self._in_bar = False
        self.equity_curve.append((ts, self.equity(c)))

    def _set_pending(self, signal: Signal | None, bar: pd.Series, ts: datetime) -> None:
        self._pending = signal
        self._pending_bar = bar if signal is not None else None
        self._pending_index = self._bar_index if signal is not None else None
        self._pending_ts = ts if signal is not None else None

    def _roll_day(self, ts: datetime) -> None:
        if self._day != ts.date():
            self._day = ts.date()
            self._day_trades = 0
            self._day_points = 0.0

    def restore_day(self, ts: datetime, trades: list[tuple[float, int]]) -> None:
        """After a restart: today's earlier (net P&L, quantity) trades count towards the strategy's own limits."""
        self._roll_day(ts)
        self._day_trades += len(trades)
        self._day_points += sum(net / max(1, qty) for net, qty in trades)

    def restore_position(self, pos: Position) -> None:
        """Carry on with a trade opened by an earlier session (execution/recovery.py)."""
        self._roll_day(pos.entry_time)
        self._day_trades += 1
        self.risk.record_entry(pos.entry_time)
        self.position = pos

    def clear_cooldown(self) -> None:
        self._cooldown_until = -1

    def drop_pending(self) -> None:
        self._pending = self._pending_bar = self._pending_index = self._pending_ts = None

    def check_range(self, ts: datetime, o: float, h: float, l: float) -> None:
        """Stop-loss / target against the range of a (1-minute) candle."""
        if self.position is not None:
            self._check_exit_levels(ts, o, h, l)

    def _current_index(self) -> int:
        """Candle index 'now': inside on_bar it is that candle; between candles (ticks) the next one."""
        return self._bar_index if self._in_bar else self._bar_index + 1

    def equity(self, price: float) -> float:
        open_pnl = self.position.unrealized_pnl(price) if self.position else 0.0
        return self.risk.capital + self.realized_pnl + open_pnl

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def execute_pending(self, ts: datetime, price: float) -> None:
        if self._pending is None:
            return
        signal, bar, index, sig_ts = self._pending, self._pending_bar, self._pending_index, self._pending_ts
        self._set_pending(None, bar, ts)
        if self._intraday and sig_ts is not None and sig_ts.date() != ts.date():
            log.debug("%s: dropping signal from previous day (%s)", ts, sig_ts)
            return
        self._roll_day(ts)
        self._execute_signal(ts, signal, price, index, bar)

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

    def end_of_day(self, ts: datetime, close: float) -> None:
        """Candle backtests: after the day's last candle, close an intraday position at its close.
        Matters when no candle starts at/after square_off_at (e.g. 25-minute candles)."""
        if self._intraday and self.position is not None:
            self._exit(ts, close, "day_end")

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

    def _execute_signal(self, ts: datetime, signal: Signal, price: float,
                        signal_index: int | None = None, signal_bar: pd.Series | None = None) -> None:
        if signal.action is SignalAction.EXIT:
            if self.position is not None:
                reason = signal.reason if signal.reason == "time_stop" else f"signal: {signal.reason}"
                self._exit(ts, price, reason)
            return

        desired = 1 if signal.action is SignalAction.ENTER_LONG else -1
        if self.position is not None:
            if self.position.side == desired:
                return
            self._exit(ts, price, f"reverse: {signal.reason}")
            if self.position is not None:  # exit failed; don't stack a new position
                return
        self._enter(ts, desired, price, signal.reason, signal_index, signal_bar)

    def _rules_block(self, ts: datetime, price: float, signal_index: int | None) -> str | None:
        r = self.rules
        if signal_index is not None and signal_index < self._cooldown_until:
            return "cooldown after loss"
        if r.max_trades_per_day is not None and self._day_trades >= r.max_trades_per_day:
            return "strategy max trades per day"
        if r.daily_loss_limit_pct is not None and self._day_points <= -(r.daily_loss_limit_pct / 100 * price):
            return "strategy daily loss limit"
        return None

    def _enter(self, ts: datetime, side: int, price: float, reason: str,
               signal_index: int | None = None, signal_bar: pd.Series | None = None) -> None:
        if not self.entries_allowed:
            return
        if self._intraday and ts.time() >= self.settings.session.no_new_entries_after:
            log.debug("%s: skip entry after cutoff", ts)
            return
        blocked = self._rules_block(ts, price, signal_index)
        if blocked:
            log.info("%s: entry blocked: %s", ts, blocked)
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

        plan = self.strategy.exit_plan(side, price, signal_bar)
        if self.rules.fixed_lots:
            qty = self.rules.fixed_lots * max(1, self.instrument.lot_size)
        else:
            qty = self.risk.position_size(price, plan.stop, self.instrument.lot_size)
        if size_mult < 1.0:
            lot = max(1, self.instrument.lot_size)
            qty = (int(qty * size_mult) // lot) * lot
        if qty <= 0:
            log.info("%s: position size is 0, skipping", ts)
            return

        tags = ""
        if self.rules.min_edge_vs_cost:
            ratio = self._edge_vs_cost(price, qty, plan)
            passed = ratio >= self.rules.min_edge_vs_cost
            if not passed and self.rules.gate_mode == "enforce":
                log.info("%s: entry blocked: aims for %.1fx its cost (< %.1fx)", ts, ratio,
                         self.rules.min_edge_vs_cost)
                return
            tags = f"gate:{'pass' if passed else 'fail'} edge/cost={ratio:.2f}"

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

        plan = self.strategy.exit_plan(side, result.avg_price, signal_bar)
        self.position = Position(
            instrument=self.instrument,
            side=side,
            quantity=result.filled_qty,
            entry_price=result.avg_price,
            entry_time=ts,
            stop_loss=plan.stop,
            target=plan.target,
            entry_charges=result.charges,
            trail_distance=plan.trail_distance,
            max_bars=plan.max_bars,
            tags=tags,
        )
        self._day_trades += 1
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
            tags=pos.tags,
        )
        self.trades.append(trade)
        self.journal.on_trade(trade)
        self.realized_pnl += trade.net_pnl
        self.position = None
        self._day_points += trade.net_pnl / max(1, trade.quantity)
        if trade.net_pnl < 0 and self.rules.cooldown_bars_after_loss:
            self._cooldown_until = self._current_index() + self.rules.cooldown_bars_after_loss
        self.risk.record_exit(ts, trade.net_pnl)
        log.info("%s EXIT %s @ %.2f net %.2f (%s)", ts, trade.direction,
                 trade.exit_price, trade.net_pnl, reason)

    def _edge_vs_cost(self, price: float, qty: int, plan) -> float:
        """Aimed-for move (target distance, else stop distance — as the scalping lab does)
        divided by the round-trip cost per unit."""
        from ..broker.costs import round_trip_cost_per_unit, segment_key

        if plan.target is not None:
            move = abs(plan.target - price)
        elif plan.stop is not None:
            move = abs(price - plan.stop)
        else:
            return float("inf")
        key = segment_key(self.instrument.segment, self.settings.product)
        cost = round_trip_cost_per_unit(price, qty, key, self.settings.costs)
        return move / cost if cost > 0 else float("inf")

    def _send(self, ts: datetime, request: OrderRequest, ref_price: float):
        result = self.broker.place_order(request, ref_price=ref_price)
        self.journal.on_order(ts, request, result, ref_price)
        return result

    def _check_exit_levels(self, ts: datetime, o: float, h: float, l: float) -> None:
        pos = self.position
        assert pos is not None
        stop_reason = "trail_stop" if pos.trail_distance is not None else "stop_loss"
        if pos.side > 0:
            if pos.stop_loss is not None and l <= pos.stop_loss:
                self._exit(ts, min(o, pos.stop_loss), stop_reason)
            elif pos.target is not None and h >= pos.target:
                self._exit(ts, max(o, pos.target), "target")
        else:
            if pos.stop_loss is not None and h >= pos.stop_loss:
                self._exit(ts, max(o, pos.stop_loss), stop_reason)
            elif pos.target is not None and l <= pos.target:
                self._exit(ts, min(o, pos.target), "target")
