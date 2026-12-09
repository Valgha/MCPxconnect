"""Live wrapper around the scalping lab's candidates (trading_bot/scalp).

It calls the lab's own feature and signal code (`build_bars`, `signals`) on each new
candle, so the live/paper bot trades exactly what the research tested: same signals,
same filters, same ATR-based exits. Parity is checked in tests/test_scalp_candidate.py.

params:
  family, filter, exit, minutes   a lab candidate, e.g. donchian | trend_er | trail1.5 | 15
  exit="pct" + pct_sl/pct_tp      percentage stop/target instead of a lab exit (the old bot)
  reverse                         exit (and reverse) on the opposite signal
  regime_min_er                   skip entries when the efficiency ratio is below this
  cooldown_minutes                after a losing trade, ignore signals for this long
  max_trades_per_day, daily_loss_limit_pct, lots   engine-enforced rules (see StrategyRules)
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from ..models import Signal, SignalAction
from ..scalp.candidates import EXITS, FAMILIES, FILTERS, Candidate, signals
from ..scalp.data import build_bars
from ..scalp.sim import ExitCfg
from .base import ExitPlan, Strategy, StrategyRules

SESSION_MINUTES = 375
MIN_BARS = 11


class ScalpCandidate(Strategy):
    name = "scalp_candidate"
    default_params = {
        "family": "donchian",
        "filter": "none",
        "exit": "trail1.5",
        "minutes": 15,
        "pct_sl": None,
        "pct_tp": None,
        "reverse": False,
        "regime_min_er": None,
        "cooldown_minutes": 0,
        "max_trades_per_day": None,
        "daily_loss_limit_pct": None,
        "lots": None,
        "min_edge_vs_cost": None,
        "gate_mode": "shadow",
    }

    def validate(self) -> None:
        p = self.params
        if p["family"] not in FAMILIES:
            raise ValueError(f"unknown family {p['family']!r}; use one of {sorted(FAMILIES)}")
        if p["filter"] not in FILTERS:
            raise ValueError(f"unknown filter {p['filter']!r}; use one of {sorted(FILTERS)}")
        if p["exit"] != "pct" and p["exit"] not in EXITS:
            raise ValueError(f"unknown exit {p['exit']!r}; use 'pct' or one of {sorted(EXITS)}")
        if p["exit"] == "pct" and not p["pct_sl"]:
            raise ValueError("exit 'pct' needs pct_sl")
        if int(p["minutes"]) < 1:
            raise ValueError("minutes must be >= 1")
        if p["gate_mode"] not in ("shadow", "enforce"):
            raise ValueError("gate_mode must be 'shadow' or 'enforce'")

    # ---- shape ---------------------------------------------------------
    @property
    def minutes(self) -> int:
        return int(self.params["minutes"])

    @property
    def candidate(self) -> Candidate:
        p = self.params
        return Candidate(p["family"], p["filter"], p["exit"], self.minutes)

    @property
    def exit_cfg(self) -> ExitCfg:
        p = self.params
        if p["exit"] == "pct":
            return ExitCfg("pct", sl=float(p["pct_sl"]),
                           tp=float(p["pct_tp"]) if p["pct_tp"] else None, reverse=bool(p["reverse"]))
        return replace(EXITS[p["exit"]], reverse=bool(p["reverse"]))

    @property
    def label(self) -> str:
        return self.candidate.id

    @property
    def warmup(self) -> int:
        return 21                                   # the lab's Rules.warmup_bars

    @property
    def candle_seconds(self) -> int:
        return self.minutes * 60

    @property
    def history_bars(self) -> int:
        """Two full sessions, so session averages, gaps and ATR are complete."""
        return 2 * math.ceil(SESSION_MINUTES / self.minutes) + 30

    @property
    def rules(self) -> StrategyRules:
        p = self.params
        cd = int(p["cooldown_minutes"] or 0)
        return StrategyRules(
            cooldown_bars_after_loss=max(1, cd // self.minutes) if cd else 0,
            max_trades_per_day=p["max_trades_per_day"],
            daily_loss_limit_pct=p["daily_loss_limit_pct"],
            fixed_lots=p["lots"],
            min_edge_vs_cost=p["min_edge_vs_cost"],
            gate_mode=p["gate_mode"],
        )

    # ---- signals -------------------------------------------------------
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) <= MIN_BARS:            # the lab's features need >10 bars (ER window)
            out = df.copy()
            out["long"] = False
            out["short"] = False
            out["atr"] = np.nan
            out["er"] = 0.0
            return out
        b = build_bars(df, "live", self.minutes)
        long_sig, short_sig = signals(b, self.candidate)
        out = df.copy()
        out["long"] = long_sig
        out["short"] = short_sig
        out["atr"] = b.atr
        out["er"] = b.er
        return out

    def _entry_ok(self, bar: pd.Series) -> bool:
        atr = float(bar["atr"])
        if not np.isfinite(atr) or atr <= 0:
            return False
        min_er = self.params["regime_min_er"]
        return min_er is None or float(bar["er"]) >= float(min_er)

    def on_bar(self, bar: pd.Series, position_side: int) -> Signal | None:
        lg, sh = bool(bar["long"]), bool(bar["short"])
        if not (lg or sh):
            return None
        direction = 1 if lg else -1
        if position_side != 0:
            if not self.params["reverse"] or direction == position_side:
                return None                         # one trade at a time, signals ignored
            if not self._entry_ok(bar):
                return Signal(SignalAction.EXIT, f"{self.label} opposite signal")
        elif not self._entry_ok(bar):
            return None
        action = SignalAction.ENTER_LONG if direction > 0 else SignalAction.ENTER_SHORT
        return Signal(action, self.label)

    def exit_plan(self, side: int, entry_price: float, signal_bar: pd.Series | None = None) -> ExitPlan:
        ex = self.exit_cfg
        if ex.kind == "pct":
            stop = entry_price - side * entry_price * ex.sl / 100
            target = entry_price + side * entry_price * ex.tp / 100 if ex.tp else None
            return ExitPlan(stop=stop, target=target)
        atr = float(signal_bar["atr"]) if signal_bar is not None else float("nan")
        if not np.isfinite(atr) or atr <= 0:
            raise ValueError("ATR-based exit needs the signal bar's ATR")
        stop = entry_price - side * ex.sl * atr
        if ex.kind == "trail":
            return ExitPlan(stop=stop, trail_distance=ex.sl * atr)
        if ex.kind == "time":
            target = entry_price + side * ex.tp * atr if ex.tp else None
            return ExitPlan(stop=stop, target=target, max_bars=ex.bars)
        return ExitPlan(stop=stop, target=entry_price + side * ex.tp * atr if ex.tp else None)
