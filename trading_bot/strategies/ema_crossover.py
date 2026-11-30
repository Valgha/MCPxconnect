"""Example strategy: fast/slow EMA crossover with % stop-loss and target.

This is a placeholder that exercises the whole pipeline — not a recommendation.
"""

from __future__ import annotations

import pandas as pd

from ..models import Signal, SignalAction
from .base import Strategy


class EmaCrossover(Strategy):
    name = "ema_crossover"
    default_params = {
        "fast": 9,
        "slow": 21,
        "stop_loss_pct": 0.5,
        "target_pct": 1.0,
        "allow_short": True,
    }

    def validate(self) -> None:
        fast, slow = int(self.params["fast"]), int(self.params["slow"])
        if fast < 1 or slow <= fast:
            raise ValueError("ema_crossover: need 1 <= fast < slow")

    @property
    def warmup(self) -> int:
        return int(self.params["slow"])

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ema_fast"] = out["close"].ewm(span=int(self.params["fast"]), adjust=False).mean()
        out["ema_slow"] = out["close"].ewm(span=int(self.params["slow"]), adjust=False).mean()
        diff = out["ema_fast"] - out["ema_slow"]
        prev = diff.shift(1)
        out["cross_up"] = (diff > 0) & (prev <= 0)
        out["cross_down"] = (diff < 0) & (prev >= 0)
        return out

    def on_bar(self, bar: pd.Series, position_side: int) -> Signal | None:
        allow_short = bool(self.params["allow_short"])
        if bar["cross_up"] and position_side <= 0:
            return Signal(SignalAction.ENTER_LONG, "ema cross up")
        if bar["cross_down"]:
            if allow_short and position_side >= 0:
                return Signal(SignalAction.ENTER_SHORT, "ema cross down")
            if position_side > 0:
                return Signal(SignalAction.EXIT, "ema cross down")
        return None
