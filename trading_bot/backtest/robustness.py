"""Out-of-sample split and stress tests — checks that a strategy isn't just curve-fit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from ..config import Settings
from ..models import Instrument
from ..strategies.registry import create_strategy
from .runner import BacktestResult, run_backtest

SUMMARY_KEYS = ["trades", "net_pnl", "win_rate_pct", "expectancy", "profit_factor",
                "max_drawdown", "charges_pct_of_gross", "sharpe_daily_annualized"]


def split_by_days(candles: pd.DataFrame, oos_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First (1 - oos_fraction) of trading days = in-sample, the rest = out-of-sample."""
    if not 0 < oos_fraction < 1:
        raise ValueError("oos_fraction must be between 0 and 1")
    days = candles.index.normalize().unique().sort_values()
    if len(days) < 2:
        raise ValueError("Need at least 2 trading days to split")
    n_is = max(1, min(len(days) - 1, round(len(days) * (1 - oos_fraction))))
    cutoff = days[n_is]
    return candles[candles.index < cutoff], candles[candles.index >= cutoff]


def _scaled_params(params: dict[str, Any], key: str, factor: float) -> dict[str, Any] | None:
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    new = value * factor
    new = max(1, round(new)) if isinstance(value, int) else round(new, 6)
    if new == value:
        return None
    return {**params, key: new}


def stress_scenarios(settings: Settings, strategy_name: str,
                     params: dict[str, Any]) -> list[tuple[str, Settings, dict[str, Any]]]:
    costs = settings.costs
    scenarios = [
        ("base", settings, params),
        ("slippage x2", replace(settings, costs=replace(costs, slippage_pct=costs.slippage_pct * 2)), params),
        ("charges x2", replace(settings, costs=replace(costs, multiplier=costs.multiplier * 2)), params),
    ]
    full = {**create_strategy(strategy_name, params).params}
    for key in full:
        for factor, label in ((0.8, "-20%"), (1.2, "+20%")):
            new = _scaled_params(full, key, factor)
            if new is None:
                continue
            try:
                create_strategy(strategy_name, new)  # validate
            except ValueError:
                continue
            scenarios.append((f"{key} {label}", settings, new))
    return scenarios


def run_stress(candles: pd.DataFrame, strategy_name: str, params: dict[str, Any],
               settings: Settings, instrument: Instrument | None = None) -> pd.DataFrame:
    rows = []
    for label, s, p in stress_scenarios(settings, strategy_name, params):
        res: BacktestResult = run_backtest(candles, create_strategy(strategy_name, p), s, instrument)
        rows.append({"scenario": label, **{k: res.metrics[k] for k in SUMMARY_KEYS}})
    return pd.DataFrame(rows).set_index("scenario")
