"""Parity: the live engine + ScalpCandidate must reproduce the scalping lab's trades exactly."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from trading_bot.backtest import run_backtest
from trading_bot.config import CostConfig, RiskConfig
from trading_bot.data.historical import generate_synthetic_candles
from trading_bot.models import Instrument
from trading_bot.scalp.candidates import EXITS, Candidate, signals
from trading_bot.scalp.data import build_bars, resample
from trading_bot.scalp.sim import ExitCfg, Rules, simulate
from trading_bot.strategies import create_strategy

INST = Instrument("SYNTH", "0", tick_size=0.01)


@pytest.fixture(scope="module")
def base_5m() -> pd.DataFrame:
    return generate_synthetic_candles(days=25, interval_minutes=5, seed=11, start_price=24000)


def _settings(no_cost_settings):
    return replace(no_cost_settings,
                   costs=CostConfig(brokerage_per_order=0, slippage_pct=0, multiplier=0),
                   risk=RiskConfig(risk_per_trade_pct=100, max_daily_loss=1e12, max_trades_per_day=10,
                                   max_open_positions=1, max_position_value_pct=100))


def _lab_trades(df, family, flt, exit_name, minutes, ex=None, rules=Rules()):
    b = build_bars(df, "SYNTH", minutes)
    lg, sh = signals(b, Candidate(family, flt, exit_name, minutes))
    t = simulate(b, lg, sh, ex or EXITS[exit_name], rules, cost_pts=0.0)
    last = len(b) - 1
    # the lab calls the very last candle's close "day_end"; the engine's finish() says end_of_data
    return [(b.ts[e], b.ts[x], s, round(ep, 2), round(xp, 2),
             "end_of_data" if (r == "day_end" and x == last) else r)
            for e, x, s, ep, xp, r in zip(t.entry, t.exit, t.side, t.entry_px, t.exit_px, t.reason)]


def _live_trades(df, settings, **params):
    strat = create_strategy("scalp_candidate", {"lots": 1, **params})
    res = run_backtest(df, strat, settings, INST)
    return [(pd.Timestamp(t.entry_time), pd.Timestamp(t.exit_time), 1 if t.direction == "LONG" else -1,
             round(t.entry_price, 2), round(t.exit_price, 2), t.exit_reason.split(":")[0])
            for t in res.trades]


def _assert_same(lab, live):
    assert len(lab) > 3, "test data should produce trades"
    assert len(live) == len(lab)
    for a, b in zip(lab, live):
        assert a[:3] == b[:3]
        assert a[3] == pytest.approx(b[3], abs=0.011)
        assert a[4] == pytest.approx(b[4], abs=0.011)
        assert a[5] == b[5]


SHORTLIST = [
    ("donchian", "trend_er", "trail1.5", 15),
    ("donchian", "none", "trail1.5", 15),
    ("orb", "none", "trail1.5", 30),
    ("vwap_trend", "chop_er", "sl1_tp2.5", 25),
    ("gap_fade", "chop_er", "time6_sl1.5", 25),
    ("donchian", "none", "time6_sl1.5", 25),
    ("ema_cross", "none", "sl1_tp1.5", 10),
]


@pytest.mark.parametrize("family,flt,exit_name,minutes", SHORTLIST)
def test_parity_with_lab(base_5m, no_cost_settings, family, flt, exit_name, minutes):
    df = resample(base_5m, minutes)
    lab = _lab_trades(df, family, flt, exit_name, minutes)
    if family == "gap_fade" and len(lab) <= 3:
        pytest.skip("too few gap days in synthetic data")
    live = _live_trades(df, _settings(no_cost_settings), family=family, filter=flt,
                        exit=exit_name, minutes=minutes)
    _assert_same(lab, live)


def test_parity_picked_ema_rules(base_5m, no_cost_settings):
    """The lab's 'regime + cooldown + daily limit (picked)' EMA variant with reversal."""
    df = base_5m
    day_limit_pts = round(float(np.nanmedian(df["close"])) * 0.005)
    rules = Rules(regime_min_er=0.4, cooldown_bars_after_loss=6, daily_loss_limit_pts=day_limit_pts)
    ex = ExitCfg("pct", sl=0.5, tp=1.0, reverse=True)
    lab = _lab_trades(df, "ema_cross", "none", "pct", 5, ex=ex, rules=rules)
    live = _live_trades(df, _settings(no_cost_settings), family="ema_cross", filter="none", exit="pct",
                        minutes=5, pct_sl=0.5, pct_tp=1.0, reverse=True, regime_min_er=0.4,
                        cooldown_minutes=30, daily_loss_limit_pct=0.5)
    # an opposite signal that can't open a new trade exits as "signal: ..."; the lab says "reverse"
    live = [(*t[:5], "reverse" if t[5] == "signal" else t[5]) for t in live]
    # note: the lab's daily limit is fixed points (0.5% of the median price); ours is 0.5% of the
    # current price — identical on this data, may differ by a trade when prices move a lot
    _assert_same(lab, live)


def test_exit_plans():
    bar = pd.Series({"atr": 20.0})
    s = create_strategy("scalp_candidate", {"exit": "trail1.5"})
    p = s.exit_plan(1, 1000, bar)
    assert p.stop == 970 and p.trail_distance == 30 and p.target is None
    s = create_strategy("scalp_candidate", {"exit": "sl1_tp2.5"})
    p = s.exit_plan(-1, 1000, bar)
    assert p.stop == 1020 and p.target == 950
    s = create_strategy("scalp_candidate", {"exit": "time6_sl1.5"})
    p = s.exit_plan(1, 1000, bar)
    assert p.max_bars == 6 and p.stop == 970
    s = create_strategy("scalp_candidate", {"exit": "pct", "pct_sl": 0.5, "pct_tp": 1.0})
    p = s.exit_plan(1, 1000, None)
    assert p.stop == pytest.approx(995) and p.target == pytest.approx(1010)


def test_validation_and_rules():
    with pytest.raises(ValueError):
        create_strategy("scalp_candidate", {"family": "nope"})
    with pytest.raises(ValueError):
        create_strategy("scalp_candidate", {"exit": "pct"})
    s = create_strategy("scalp_candidate", {"minutes": 5, "cooldown_minutes": 30, "lots": 2})
    assert s.rules.cooldown_bars_after_loss == 6 and s.rules.fixed_lots == 2
    assert s.candle_seconds == 300 and s.history_bars == 2 * 75 + 30
