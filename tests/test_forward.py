from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from trading_bot.backtest import run_backtest
from trading_bot.backtest.forward import edge_stats, scorecard
from trading_bot.config import ConfigError, CostConfig, FeedConfig, RiskConfig
from trading_bot.data.historical import generate_synthetic_candles
from trading_bot.data.instruments import nearest_future
from trading_bot.execution.live_runner import LiveRunner, StrategySpec
from trading_bot.execution.strategy_set import load_strategy_set
from trading_bot.feed import CandleBuilder, ReplayTickSource, generate_synthetic_ticks
from trading_bot.models import Instrument, Tick
from trading_bot.monitor.panel import build_status
from trading_bot.monitor.status import StatusWriter
from trading_bot.risk import KillSwitch
from trading_bot.storage import SqliteJournal
from trading_bot.strategies import create_strategy


@pytest.fixture
def settings(tmp_path, no_cost_settings):
    return replace(no_cost_settings, feed=FeedConfig(candle_seconds=60),
                   db_path=tmp_path / "bot.db", status_file=tmp_path / "status.json",
                   kill_switch_file=tmp_path / "KILL")


# ---- strategy set ---------------------------------------------------------------
def test_default_strategy_set_loads():
    specs = load_strategy_set()
    ids = [s.id for s in specs]
    assert "donchian_trend_15m" in ids and "ema_picked_5m" in ids
    d = next(s for s in specs if s.id == "donchian_trend_15m")
    assert d.params["lots"] == 1 and d.params["min_edge_vs_cost"] == 3
    assert d.capital == 100000 and d.risk["max_daily_loss"] == 25000


def test_strategy_set_validation(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text("strategies:\n  - id: x\n    params: {family: nope}\n")
    with pytest.raises(ConfigError):
        load_strategy_set(bad)
    bad.write_text("strategies:\n  - id: a\n  - id: a\n")
    with pytest.raises(ConfigError):
        load_strategy_set(bad)
    bad.write_text("defaults: {risk: {not_a_limit: 1}}\nstrategies:\n  - id: a\n")
    with pytest.raises(ConfigError):
        load_strategy_set(bad)


# ---- multi-strategy runner -----------------------------------------------------------
SPECS = [
    StrategySpec("ema_fast", "ema_crossover", {"fast": 3, "slow": 8}),
    StrategySpec("donchian_5m", "scalp_candidate",
                 {"family": "donchian", "filter": "none", "exit": "trail1.5", "minutes": 5, "lots": 1},
                 capital=50000, risk={"max_daily_loss": 99999}),
]


def test_multi_runner_independent_books(settings, tmp_path):
    path = generate_synthetic_ticks(tmp_path / "ticks", symbol="AAA-EQ", token="7", ticks_per_minute=10)
    journals = {}

    def factory(spec):
        first = next(iter(journals.values()), None)
        j = SqliteJournal(settings.db_path, f"run-{spec.id}", autocommit_every=50, share_with=first)
        j.start_run("replay", spec.id, spec.params, ["AAA-EQ"], label="grp")
        journals[spec.id] = j
        return j, j.run_id

    runner = LiveRunner(settings, None, None, [Instrument("AAA-EQ", "7")], None, KillSwitch(None),
                        strategies=SPECS, journal_factory=factory, mode="replay",
                        status_writer=StatusWriter(settings.status_file, interval=3600))
    assert set(runner.slots) == {"ema_fast|AAA-EQ", "donchian_5m|AAA-EQ"}
    assert runner.slots["ema_fast|AAA-EQ"].builder.seconds == 60
    assert runner.slots["donchian_5m|AAA-EQ"].builder.seconds == 300
    assert runner.books["donchian_5m"].settings.capital == 50000
    assert runner.books["donchian_5m"].risk is not runner.books["ema_fast"].risk

    total = runner.run_replay(ReplayTickSource([path]))
    for sid, j in reversed(list(journals.items())):
        j.end_run(runner.strategy_metrics[sid])
        j.close()

    per = runner.strategy_metrics
    assert per["ema_fast"]["trades"] > 0 and per["donchian_5m"]["trades"] > 0
    assert total["trades"] == per["ema_fast"]["trades"] + per["donchian_5m"]["trades"]
    with sqlite3.connect(settings.db_path) as conn:
        counts = dict(conn.execute("SELECT run_id, COUNT(*) FROM trades GROUP BY run_id").fetchall())
    assert counts == {"run-ema_fast": per["ema_fast"]["trades"], "run-donchian_5m": per["donchian_5m"]["trades"]}

    status = json.loads(settings.status_file.read_text())
    assert {s["id"] for s in status["strategies"]} == {"ema_fast", "donchian_5m"}
    assert sorted(status["run_ids"]) == ["run-donchian_5m", "run-ema_fast"]
    assert status["capital"] == settings.capital + 50000
    # donchian trades 1 lot of a lot-size-1 instrument
    assert all(t.quantity == 1 for t in runner.all_trades(runner.books["donchian_5m"]))

    out = build_status(settings)
    assert out["current_run"]["run_id"] == "2 strategies"
    assert {t["strategy"] for t in out["trades"]} <= {"ema_fast", "donchian_5m"}
    json.dumps(out, allow_nan=False)          # valid JSON for the browser (no NaN)


def test_preload_resamples_and_skips_current_bucket(settings):
    runner = LiveRunner(settings, None, None, [Instrument("AAA-EQ", "7")], None, KillSwitch(None),
                        strategies=SPECS)
    hist = generate_synthetic_candles(days=2, interval_minutes=1, seed=3)
    now = datetime(2026, 1, 6, 10, 2, 30)
    runner.preload_history("AAA-EQ", hist[hist.index < now], now=now)
    s5 = runner.slots["donchian_5m|AAA-EQ"]
    assert s5.index[-1] == datetime(2026, 1, 6, 9, 55)      # 10:00 bucket is still forming
    assert (s5.index[-1] - s5.index[-2]) == timedelta(minutes=5)
    s1 = runner.slots["ema_fast|AAA-EQ"]
    assert s1.index[-1] == datetime(2026, 1, 6, 10, 1)


def test_starting_mid_candle_keeps_its_true_range(settings):
    """2026-12-23: a session started at 11:36 built the 11:15 candle from its last 9 minutes only."""
    minutes = pd.date_range("2026-12-01 09:15", periods=20, freq="min")
    hist = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10}, index=minutes)
    hist.loc[minutes[16], ["high", "low"]] = [110.0, 90.0]          # 09:31, before the bot started
    inst = Instrument("AAA-EQ", "1", "NSE")
    runner = LiveRunner(settings, "ema_crossover", None, [inst], None, KillSwitch(settings.kill_switch_file),
                        strategies=[StrategySpec("a", "scalp_candidate", {"minutes": 15})])
    now = datetime(2026, 12, 1, 9, 35)
    runner.preload_history("AAA-EQ", hist, now=now)
    slot = runner.slots["a|AAA-EQ"]
    assert slot.index == [datetime(2026, 12, 1, 9, 15)]             # only the finished candle
    slot.builder.on_tick(Tick(now, "1", 104.0))
    done, = slot.builder.on_tick(Tick(datetime(2026, 12, 1, 9, 45), "1", 105.0))
    assert (done.start, done.open, done.high, done.low, done.close) == (
        datetime(2026, 12, 1, 9, 30), 100.0, 110.0, 90.0, 104.0)


def test_candle_builder_anchor():
    b = CandleBuilder(1500, anchor_seconds=9 * 3600 + 15 * 60)       # 25-minute candles from 09:15
    assert b.bucket_start(datetime(2026, 1, 5, 9, 39)) == datetime(2026, 1, 5, 9, 15)
    assert b.bucket_start(datetime(2026, 1, 5, 9, 40)) == datetime(2026, 1, 5, 9, 40)
    assert b.bucket_start(datetime(2026, 1, 5, 15, 6)) == datetime(2026, 1, 5, 15, 5)


# ---- cost gate --------------------------------------------------------------------
def _gate_run(no_cost_settings, mode, ratio):
    costs = CostConfig(brokerage_per_order=20, slippage_pct=0.02)
    s = replace(no_cost_settings, costs=costs,
                risk=RiskConfig(1, 1e12, 10, 1, 100))
    strat = create_strategy("scalp_candidate", {"family": "donchian", "exit": "trail1.5", "minutes": 5,
                                                "lots": 1, "min_edge_vs_cost": ratio, "gate_mode": mode})
    df = generate_synthetic_candles(days=6, interval_minutes=5, seed=5, start_price=24000)
    return run_backtest(df, strat, s, Instrument("NIFTYFUT", "1", "NFO", lot_size=65, segment="FUT"))


def test_cost_gate_shadow_tags_and_enforce_blocks(no_cost_settings):
    shadow = _gate_run(no_cost_settings, "shadow", 1e6)            # impossible ratio: all fail
    assert shadow.trades and all(t.tags.startswith("gate:fail") for t in shadow.trades)
    assert _gate_run(no_cost_settings, "enforce", 1e6).trades == []
    easy = _gate_run(no_cost_settings, "shadow", 0.01)
    assert all(t.tags.startswith("gate:pass") for t in easy.trades)
    assert len(easy.trades) == len(shadow.trades)                   # shadow never changes trading


def test_next_day_signal_is_dropped(no_cost_settings):
    from trading_bot.models import Signal, SignalAction
    from trading_bot.strategies.base import Strategy

    class LastBarSignal(Strategy):
        name = "last_bar"

        def prepare(self, df):
            return df

        def on_bar(self, bar, side):
            return Signal(SignalAction.ENTER_LONG, "eod") if bar.name.time().hour == 15 and side == 0 else None

    idx = pd.to_datetime(["2026-01-05 14:50", "2026-01-05 15:10", "2026-01-06 09:15", "2026-01-06 09:20"])
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1}, index=idx)
    res = run_backtest(df, LastBarSignal(), no_cost_settings)
    assert res.trades == []        # 15:10 signal must not fill at the next day's open


# ---- scorecard ----------------------------------------------------------------------
def test_edge_stats():
    s = edge_stats(pd.Series([100.0] * 20 + [-50.0] * 20))          # mean 25
    assert s["n"] == 40 and s["expectancy"] == 25.0
    assert 0.9 < s["p_edge"] < 1.0
    assert s["trades_needed"] == 0
    weak = edge_stats(pd.Series([100.0, -95.0] * 10))               # mean 2.5, sd ~100
    assert 0.5 < weak["p_edge"] < 0.6 and weak["trades_needed"] > 1000
    assert edge_stats(pd.Series([-10.0, -20.0, -5.0]))["p_edge"] < 0.1
    assert edge_stats(pd.Series([], dtype=float))["p_edge"] is None


def _seed_trades(db, strategy, nets, mode="paper", label="g", tags="gate:pass", charges=10.0):
    j = SqliteJournal(db, f"r-{strategy}-{mode}")
    j.start_run(mode, strategy, {"family": "donchian", "filter": "none", "exit": "trail1.5", "minutes": 15},
                ["X"], label=label)
    from trading_bot.models import Trade
    t0 = datetime(2026, 12, 1, 10, 0)
    for i, n in enumerate(nets):
        j.on_trade(Trade("X", "LONG", 1, t0 + timedelta(days=i // 3, minutes=i), 100.0,
                         t0 + timedelta(days=i // 3, minutes=i + 5), 100.0 + n + charges, "target",
                         charges, tags))
    j.close()


def test_scorecard_verdicts(tmp_path):
    db = tmp_path / "bot.db"
    _seed_trades(db, "winner", [120.0, -40.0] * 25)                   # 50 trades, mean +40
    _seed_trades(db, "loser", [-60.0, 20.0] * 20)                     # mean -20
    _seed_trades(db, "broker_food", [5.0, -1.0] * 20, charges=30.0)   # gross 32/trade avg, charges 30
    _seed_trades(db, "new", [50.0] * 5)
    _seed_trades(db, "replayed", [1000.0] * 40, mode="replay")
    card = scorecard(db)
    assert "replayed" not in card.index                               # paper only by default
    assert card.loc["winner", "verdict"] == "ready for a 1-lot live trial"
    assert card.loc["loser", "verdict"] == "drop: losing after costs"
    assert card.loc["broker_food", "verdict"].startswith("drop: charges eat")
    assert card.loc["new", "verdict"] == "collecting data (5/30 trades)"
    assert card.loc["winner", "gate_pass_trades"] == 50
    assert card.loc["winner", "days"] >= 10
    assert len(scorecard(db, label="nope")) == 0


def test_panel_includes_scorecard(settings):
    import trading_bot.monitor.panel as panel

    panel._SCORECARD_CACHE.update(at=0.0)
    _seed_trades(settings.db_path, "winner", [120.0, -40.0] * 20)
    _seed_trades(settings.db_path, "few", [5.0])                 # 1 trade: NaN stats -> null
    out = build_status(settings)
    names = {r["strategy"] for r in out["scorecard"]}
    assert names == {"winner", "few"}
    text = json.dumps(out, allow_nan=False, default=str)       # must be valid JSON for the browser
    assert "ready for a 1-lot live trial" in text


def test_journal_migration_adds_tags(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:      # a database created before the tags column existed
        conn.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, run_id TEXT, symbol TEXT, direction TEXT,"
                     " quantity INTEGER, entry_time TEXT, entry_price REAL, exit_time TEXT, exit_price REAL,"
                     " exit_reason TEXT, gross_pnl REAL, charges REAL, net_pnl REAL, holding_seconds REAL)")
    SqliteJournal(db, "x").close()
    with sqlite3.connect(db) as conn:
        assert "tags" in {r[1] for r in conn.execute("PRAGMA table_info(trades)")}


# ---- instruments -------------------------------------------------------------------------
def test_nearest_future():
    recs = [
        {"name": "NIFTY", "instrumenttype": "FUTIDX", "exch_seg": "NFO", "expiry": "30DEC2026",
         "symbol": "NIFTY30DEC26FUT", "token": "1", "lotsize": "65", "tick_size": "10"},
        {"name": "NIFTY", "instrumenttype": "FUTIDX", "exch_seg": "NFO", "expiry": "27JAN2027",
         "symbol": "NIFTY27JAN27FUT", "token": "2", "lotsize": "65", "tick_size": "10"},
        {"name": "NIFTY", "instrumenttype": "FUTIDX", "exch_seg": "NFO", "expiry": "25NOV2026",
         "symbol": "NIFTY25NOV26FUT", "token": "0", "lotsize": "65", "tick_size": "10"},
        {"name": "NIFTY", "instrumenttype": "OPTIDX", "exch_seg": "NFO", "expiry": "02DEC2026",
         "symbol": "NIFTY02DEC2624000CE", "token": "9", "lotsize": "65", "tick_size": "5"},
    ]
    inst = nearest_future("nifty", recs, today=date(2026, 12, 1))
    assert inst.symbol == "NIFTY30DEC26FUT" and inst.segment == "FUT" and inst.lot_size == 65
    assert inst.exchange == "NFO" and inst.tick_size == 0.1
    with pytest.raises(KeyError):
        nearest_future("BANKNIFTY", recs, today=date(2026, 12, 1))
