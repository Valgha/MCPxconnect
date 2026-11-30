"""Strategy interface.

A strategy:
  1. `prepare(df)`  — adds indicator columns to the candle DataFrame (vectorised, no look-ahead).
  2. `on_bar(bar, position_side)` — given the just-closed candle (a row of the prepared
     DataFrame) and the current position (+1 long, -1 short, 0 flat), returns a Signal or None.
  3. `exit_levels(side, entry_price)` — stop-loss / target prices for a new position.

The engine acts on signals at the NEXT candle's open, so the same code works for
backtests, paper trading and live trading.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

from ..models import Signal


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
