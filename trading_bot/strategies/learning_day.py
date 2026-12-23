"""Paper experiment: trade the learning model's first forecast of the day that beats the cost; out at 15:15.

The model file is prepared before the session (research/learning_day.py). If it is missing or was not
updated after the previous session, the strategy does not trade.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..models import Signal, SignalAction
from ..research.learning_day import MINUTES, WINDOW, LearnedModel, intraday_features, model_path
from ..scalp.data import build_bars
from .base import ExitPlan, Strategy, StrategyRules

log = logging.getLogger(__name__)
HOME = ROOT / "state" / "learning_day"


class LearningDay(Strategy):
    name = "learning_day"
    default_params = {"mode": "daily", "stop_pct": 1.0, "lots": 1, "home": None}

    def __init__(self, **params):
        super().__init__(**params)
        self._model: LearnedModel | None = None
        self._warned = False

    def validate(self) -> None:
        if self.params["mode"] not in ("daily", "yearly"):
            raise ValueError("mode must be 'daily' or 'yearly'")
        if not 0 < float(self.params["stop_pct"]) <= 3:
            raise ValueError("stop_pct must be above 0 and at most 3")

    @property
    def label(self) -> str:
        return f"learning_day|{self.params['mode']}|sl{self.params['stop_pct']:g}|{MINUTES}m"

    @property
    def warmup(self) -> int:
        return 50

    @property
    def candle_seconds(self) -> int:
        return MINUTES * 60

    @property
    def history_bars(self) -> int:
        return WINDOW

    @property
    def rules(self) -> StrategyRules:
        return StrategyRules(max_trades_per_day=1, fixed_lots=self.params["lots"])

    def _ready(self, previous_session) -> LearnedModel | None:
        if self._model is None or self._model.facts_date != previous_session:
            path = model_path(Path(self.params["home"] or HOME), self.params["mode"])
            self._model = LearnedModel.load(path) if path.exists() else None
        if self._model is None or self._model.facts_date != previous_session:
            if not self._warned:
                have = self._model.facts_date if self._model else "no model"
                log.warning("%s: not trading; model is from %s, the previous session was %s", self.label, have, previous_session)
                self._warned = True
            return None
        return self._model

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["forecast"], out["hurdle"] = np.nan, np.nan
        days = df.index.normalize()
        earlier = days[days < days[-1]]
        if len(df) <= self.warmup or not len(earlier):
            return out
        m = self._ready(earlier[-1].date())
        if m is not None:
            X = intraday_features(build_bars(df, "live", MINUTES)).iloc[[-1]].assign(**m.facts)
            out.iloc[-1, out.columns.get_loc("forecast")] = m.forecast(X)[0]
            out["hurdle"] = m.cost
        return out

    def on_bar(self, bar: pd.Series, position_side: int) -> Signal | None:
        f = float(bar["forecast"])
        if position_side or not np.isfinite(f) or abs(f) <= float(bar["hurdle"]):
            return None
        return Signal(SignalAction.ENTER_LONG if f > 0 else SignalAction.ENTER_SHORT, f"{self.label} forecast {f:+.2%}")

    def exit_plan(self, side: int, entry_price: float, signal_bar: pd.Series | None = None) -> ExitPlan:
        return ExitPlan(stop=entry_price * (1 - side * float(self.params["stop_pct"]) / 100))
