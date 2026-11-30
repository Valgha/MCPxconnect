from __future__ import annotations

import pandas as pd
import pytest

from trading_bot.backtest import run_backtest
from trading_bot.broker import LiveTradingDisabled, MockBroker
from trading_bot.config import AngelCredentials, CostConfig
from trading_bot.data.historical import generate_synthetic_candles
from trading_bot.models import Instrument, OrderRequest, OrderStatus, Side, Signal, SignalAction
from trading_bot.strategies.base import Strategy

from .conftest import make_bars


class Scripted(Strategy):
    """Emits a fixed signal at given timestamps (for deterministic engine tests)."""

    name = "scripted"
    default_params = {"stop_loss_pct": 1.0, "target_pct": 2.0}

    def __init__(self, script: dict, **params):
        super().__init__(**params)
        self.script = script

    def prepare(self, df):
        return df

    def on_bar(self, bar, position_side):
        action = self.script.get(bar.name)
        return Signal(action, "scripted") if action else None


def _ts(s):
    return pd.Timestamp(s)


def test_entry_at_next_open_then_target(no_cost_settings, instrument):
    bars = make_bars([
        ("2026-01-05 09:15", 100, 100, 100, 100),   # signal here
        ("2026-01-05 09:20", 100, 101, 99.5, 100.5),  # enter @100 open
        ("2026-01-05 09:25", 101, 102.5, 100.5, 102),  # target 102 hit
        ("2026-01-05 09:30", 102, 102, 102, 102),
    ])
    strat = Scripted({_ts("2026-01-05 09:15"): SignalAction.ENTER_LONG})
    res = run_backtest(bars, strat, no_cost_settings, instrument)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.entry_price == 100 and t.exit_price == 102 and t.exit_reason == "target"
    # risk 1000 / 1 per share = 1000 shares; value cap 100% -> 1000
    assert t.quantity == 1000
    assert t.net_pnl == pytest.approx(2000)


def test_stop_checked_before_target_and_gap_fill(no_cost_settings, instrument):
    bars = make_bars([
        ("2026-01-05 09:15", 100, 100, 100, 100),
        ("2026-01-05 09:20", 100, 100, 100, 100),     # enter long @100, SL 99
        ("2026-01-05 09:25", 98, 103, 97, 101),       # gaps below SL; both hit -> SL at open 98
    ])
    strat = Scripted({_ts("2026-01-05 09:15"): SignalAction.ENTER_LONG})
    t = run_backtest(bars, strat, no_cost_settings, instrument).trades[0]
    assert t.exit_reason == "stop_loss" and t.exit_price == 98


def test_short_and_square_off(no_cost_settings, instrument):
    bars = make_bars([
        ("2026-01-05 15:05", 100, 100, 100, 100),     # signal, but after 15:00 cutoff -> no entry
        ("2026-01-05 15:10", 100, 100, 100, 100),
    ])
    strat = Scripted({_ts("2026-01-05 15:05"): SignalAction.ENTER_SHORT})
    assert run_backtest(bars, strat, no_cost_settings, instrument).trades == []

    bars = make_bars([
        ("2026-01-05 14:50", 100, 100, 100, 100),
        ("2026-01-05 14:55", 100, 100, 100, 100),     # short @100
        ("2026-01-05 15:15", 99.5, 99.5, 99.5, 99.5),  # square-off at open
    ])
    strat = Scripted({_ts("2026-01-05 14:50"): SignalAction.ENTER_SHORT})
    t = run_backtest(bars, strat, no_cost_settings, instrument).trades[0]
    assert t.direction == "SHORT" and t.exit_reason == "square_off"
    assert t.gross_pnl == pytest.approx(0.5 * t.quantity)


def test_reverse_position(no_cost_settings, instrument):
    bars = make_bars([
        ("2026-01-05 09:15", 100, 100, 100, 100),
        ("2026-01-05 09:20", 100, 100.5, 99.5, 100),   # long @100
        ("2026-01-05 09:25", 100, 100.5, 99.5, 100),   # reverse -> short @100
        ("2026-01-05 09:30", 100, 100, 100, 100),
    ])
    strat = Scripted({
        _ts("2026-01-05 09:15"): SignalAction.ENTER_LONG,
        _ts("2026-01-05 09:20"): SignalAction.ENTER_SHORT,
    })
    trades = run_backtest(bars, strat, no_cost_settings, instrument).trades
    assert [t.direction for t in trades] == ["LONG", "SHORT"]
    assert trades[0].exit_reason.startswith("reverse")
    assert trades[1].exit_reason == "end_of_data"


def test_synthetic_backtest_end_to_end(no_cost_settings):
    from trading_bot.strategies import create_strategy

    candles = generate_synthetic_candles(days=10, seed=7)
    res = run_backtest(candles, create_strategy("ema_crossover"), no_cost_settings)
    assert res.metrics["trades"] == len(res.trades) > 0
    assert res.metrics["net_pnl"] == pytest.approx(sum(t.net_pnl for t in res.trades), abs=0.01)
    assert res.equity.iloc[-1] == pytest.approx(100000 + res.metrics["net_pnl"], abs=0.01)
    # intraday: nothing held overnight
    for t in res.trades:
        assert t.entry_time.date() == t.exit_time.date()


def test_mock_broker_slippage_and_charges(instrument):
    broker = MockBroker(CostConfig(brokerage_per_order=20, brokerage_pct=0.03,
                                   statutory_pct=0.0, slippage_pct=0.1))
    buy = broker.place_order(OrderRequest(instrument, Side.BUY, 10), ref_price=100)
    assert buy.status is OrderStatus.COMPLETE and buy.avg_price == 100.1
    assert buy.charges == pytest.approx(0.3, abs=0.01)  # 0.03% of 1001 < 20 cap
    sell = broker.place_order(OrderRequest(instrument, Side.SELL, 10), ref_price=100)
    assert sell.avg_price == 99.9
    assert broker.get_positions() == []
    rejected = broker.place_order(OrderRequest(instrument, Side.BUY, 10))
    assert rejected.status is OrderStatus.REJECTED


def test_angel_broker_blocks_orders_without_live_flag(instrument):
    from trading_bot.broker.angelone import AngelOneBroker

    broker = AngelOneBroker(AngelCredentials("k", "c", "1234", "SECRET"), live_enabled=False)
    with pytest.raises(LiveTradingDisabled):
        broker.place_order(OrderRequest(instrument, Side.BUY, 1))
    assert "SECRET" not in repr(broker._creds) and "1234" not in repr(broker._creds)
