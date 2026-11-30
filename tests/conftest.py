from __future__ import annotations

import pandas as pd
import pytest

from trading_bot.config import CostConfig, RiskConfig, Settings, StrategyConfig
from trading_bot.models import Instrument


@pytest.fixture
def no_cost_settings() -> Settings:
    return Settings(
        capital=100000,
        risk=RiskConfig(risk_per_trade_pct=1.0, max_daily_loss=5000, max_trades_per_day=10,
                        max_open_positions=1, max_position_value_pct=100),
        costs=CostConfig(brokerage_per_order=0, brokerage_pct=0, statutory_pct=0, slippage_pct=0),
        strategy=StrategyConfig(),
    )


@pytest.fixture
def instrument() -> Instrument:
    return Instrument(symbol="TEST-EQ", token="1", tick_size=0.05)


def make_bars(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    """rows: (timestamp, open, high, low, close)."""
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["volume"] = 1000
    return df.set_index("timestamp")
