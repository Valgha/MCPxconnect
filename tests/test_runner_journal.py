import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta

import pandas as pd
import pytest

from trading_bot.backtest import run_backtest, run_stress, split_by_days
from trading_bot.broker import MockBroker
from trading_bot.config import FeedConfig
from trading_bot.data.historical import generate_synthetic_candles
from trading_bot.execution.live_runner import LiveRunner
from trading_bot.feed import ReplayTickSource, generate_synthetic_ticks
from trading_bot.models import Instrument, Tick
from trading_bot.risk import KillSwitch
from trading_bot.storage import SqliteJournal
from trading_bot.strategies import create_strategy


def test_split_by_days():
    candles = generate_synthetic_candles(days=10, interval_minutes=5)
    is_df, oos_df = split_by_days(candles, 0.3)
    assert len(is_df.index.normalize().unique()) == 7
    assert len(oos_df.index.normalize().unique()) == 3
    assert is_df.index.max() < oos_df.index.min()


def test_stress_table(no_cost_settings):
    candles = generate_synthetic_candles(days=3, interval_minutes=5)
    table = run_stress(candles, "ema_crossover", {}, no_cost_settings)
    assert {"base", "slippage x2", "charges x2", "fast -20%", "slow +20%"} <= set(table.index)
    assert "allow_short -20%" not in table.index   # booleans aren't scaled


def test_backtest_journal_and_views(tmp_path, no_cost_settings):
    db = tmp_path / "bot.db"
    j = SqliteJournal(db, "run-1", autocommit_every=50)
    j.start_run("backtest", "ema_crossover", {}, ["SYNTH"])
    res = run_backtest(generate_synthetic_candles(days=5), create_strategy("ema_crossover"),
                       no_cost_settings, journal=j)
    j.end_run(res.metrics)
    j.close()

    with sqlite3.connect(db) as conn:
        n_trades = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
        n_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        n_signals = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        summary = conn.execute("SELECT trades, net_pnl FROM run_summary").fetchone()
        daily = conn.execute("SELECT SUM(net_pnl) FROM daily_pnl").fetchone()[0]
    assert n_trades == len(res.trades) > 0
    assert n_orders == 2 * n_trades
    assert n_signals >= n_trades
    assert summary[0] == n_trades
    assert summary[1] == pytest.approx(res.metrics["net_pnl"], abs=0.05)
    assert daily == pytest.approx(res.metrics["net_pnl"], abs=0.05)


def _runner(settings, instruments, journal=None):
    return LiveRunner(settings, "ema_crossover", {"fast": 3, "slow": 8}, instruments,
                      MockBroker(settings.costs), KillSwitch(None), journal=journal)


def test_replay_runner_end_to_end(tmp_path, no_cost_settings):
    settings = replace(no_cost_settings, feed=FeedConfig(candle_seconds=60))
    path = generate_synthetic_ticks(tmp_path / "ticks", symbol="AAA-EQ", token="7", ticks_per_minute=20)
    src = ReplayTickSource([path])
    db = tmp_path / "bot.db"
    j = SqliteJournal(db, "replay-1", autocommit_every=100)
    j.start_run("replay", "ema_crossover", {}, src.symbols)
    runner = _runner(settings, [Instrument("AAA-EQ", "7")], j)
    metrics = runner.run_replay(src)
    j.end_run(metrics)
    j.close()

    trades = runner.all_trades()
    assert metrics["trades"] == len(trades) > 0
    for t in trades:
        assert t.exit_time.time() <= settings.session.square_off_at.replace(minute=16)
        assert t.entry_time.time() < settings.session.no_new_entries_after
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == len(trades)
        assert conn.execute("SELECT COUNT(*) FROM equity").fetchone()[0] > 300


def test_signal_fills_on_next_tick_and_tick_stop(no_cost_settings):
    """Entry fills at the first tick after the signal candle; stop triggers intra-candle."""
    settings = replace(no_cost_settings, feed=FeedConfig(candle_seconds=60))
    inst = Instrument("AAA-EQ", "7")
    runner = _runner(settings, [inst])
    # warm-up: flat then falling candles, then a sharp rise to force a cross-up
    hist = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": [100.0] * 20 + [99.0] * 5,
         "volume": 1},
        index=pd.date_range("2026-01-05 09:15", periods=25, freq="1min"),
    )
    runner.preload_history("AAA-EQ", hist)
    t = datetime(2026, 1, 5, 9, 40, 0)
    runner.process_tick("AAA-EQ", Tick(t, "7", 105.0))                       # candle 09:40 opens
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=61), "7", 106.0))  # closes it -> cross up
    engine = runner.slots["AAA-EQ"].engine
    assert engine.position is not None and engine.position.side == 1
    assert engine.position.entry_price == 106.0                              # filled at this tick
    stop = engine.position.stop_loss
    assert stop == pytest.approx(106.0 * 0.995)
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=65), "7", 105.6))   # above stop
    assert engine.position is not None
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=70), "7", 105.0))   # below stop
    assert engine.position is None
    assert engine.trades[-1].exit_reason == "stop_loss"
    assert engine.trades[-1].exit_price == 105.0


def test_tick_square_off(no_cost_settings):
    settings = replace(no_cost_settings, feed=FeedConfig(candle_seconds=60))
    runner = _runner(settings, [Instrument("AAA-EQ", "7")])
    hist = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": [100.0] * 20 + [99.0] * 5,
         "volume": 1},
        index=pd.date_range("2026-01-05 14:30", periods=25, freq="1min"),
    )
    runner.preload_history("AAA-EQ", hist)
    t = datetime(2026, 1, 5, 14, 55, 0)
    runner.process_tick("AAA-EQ", Tick(t, "7", 105.0))
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=61), "7", 105.5))
    engine = runner.slots["AAA-EQ"].engine
    assert engine.position is not None
    runner.process_tick("AAA-EQ", Tick(datetime(2026, 1, 5, 15, 15, 1), "7", 105.2))
    assert engine.position is None and engine.trades[-1].exit_reason == "square_off"
