"""Strategy interface.

A strategy:
  1. `prepare(df)`  — adds indicator columns to the candle DataFrame (vectorised, no look-ahead).
  2. `on_bar(bar, position_side)` — given the just-closed candle (a row of the prepared
     DataFrame) and the current position (+1 long, -1 short, 0 flat), returns a Signal or None.
  3. `exit_plan(side, entry_price, signal_bar)` — how a new position exits: fixed stop /
     target, ATR trailing stop, time stop. Default: `exit_levels()` percentage levels.
  4. `rules` — per-strategy entry rules the engine enforces (cooldown after a loss, trades per
     day, daily loss limit in points, fixed lot sizing).

The engine acts on signals at the NEXT candle's open, so the same code works for
backtests, paper trading and live trading.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd

from ..models import Signal


@dataclass(frozen=True)
class ExitPlan:
    stop: float | None = None              # initial stop price
    target: float | None = None            # target price
    trail_distance: float | None = None    # trailing stop: best close so far -/+ this distance
    max_bars: int | None = None            # time stop: exit at the open of the bar after N bars


@dataclass(frozen=True)
class StrategyRules:
    cooldown_bars_after_loss: int = 0      # signals from the losing exit's bar + N-1 are ignored
    max_trades_per_day: int | None = None
    daily_loss_limit_pct: float | None = None   # stop new entries once day's points <= -pct% of price
    fixed_lots: int | None = None          # size = lots x lot size (bypasses risk-based sizing)
    # Cost gate: a trade must aim for a move >= min_edge_vs_cost x its round-trip cost
    # (charges + slippage). "shadow" trades anyway and tags the trade gate:pass / gate:fail
    # (paper trading: measures whether the gate helps); "enforce" skips failing trades.
    min_edge_vs_cost: float | None = None
    gate_mode: str = "shadow"


class Strategy(ABC):
    name: ClassVar[str] = "base"
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, **params: Any):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}")
        self.params: dict[str, Any] = {**self.default_params, **params}
        self.validate()

    def validate(self) -> None:
        """Override to check parameter values."""

    @property
    def warmup(self) -> int:
        """Bars needed before signals are meaningful."""
        return 0

    @property
    def candle_seconds(self) -> int | None:
        """Candle size this strategy trades on (None = settings.feed.candle_seconds)."""
        return None

    @property
    def history_bars(self) -> int:
        """Candles kept for `prepare()` in live trading."""
        return max(200, self.warmup * 5)

    @property
    def rules(self) -> StrategyRules:
        return StrategyRules()

    def exit_plan(self, side: int, entry_price: float, signal_bar: pd.Series | None = None) -> ExitPlan:
        stop, target = self.exit_levels(side, entry_price)
        return ExitPlan(stop=stop, target=target)

    @abstractmethod
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame: ...

    @abstractmethod
    def on_bar(self, bar: pd.Series, position_side: int) -> Signal | None: ...

    def exit_levels(self, side: int, entry_price: float) -> tuple[float | None, float | None]:
        """Default: percentage stop-loss/target from `stop_loss_pct` / `target_pct` params."""
        sl_pct = self.params.get("stop_loss_pct")
        tgt_pct = self.params.get("target_pct")
        stop = entry_price * (1 - side * sl_pct / 100) if sl_pct else None
        target = entry_price * (1 + side * tgt_pct / 100) if tgt_pct else None
        return stop, target
