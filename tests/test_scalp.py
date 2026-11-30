import numpy as np
import pandas as pd
import pytest

from trading_bot.config import load_settings
from trading_bot.research.index_derivatives import NIFTY, signal_trades
from trading_bot.scalp.candidates import FAMILIES, Candidate, generate, signals
from trading_bot.scalp.data import build_bars, resample
from trading_bot.scalp.sim import ExitCfg, Rules, simulate
from trading_bot.scalp.validate import pbo_cscv


def _bars(days=12, seed=0, start=25000.0):
    rng = np.random.default_rng(seed)
    rows, price = [], start
    for d in pd.bdate_range("2026-10-05", periods=days):
        drift = rng.normal(0, 0.0006)
        for k in range(75):
            o = price
            c = o * (1 + drift + rng.normal(0, 0.0012))
            h, l = max(o, c) * (1 + abs(rng.normal(0, 0.0004))), min(o, c) * (1 - abs(rng.normal(0, 0.0004)))
            rows.append((d + pd.Timedelta(minutes=555 + 5 * k), o, h, l, c, 0.0))
            price = c
        price *= 1 + rng.normal(0, 0.004)
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).set_index("timestamp")


def test_generates_1000_unique_candidates():
    c = generate(5)
    assert len(c) == 1000 and len({x.id for x in c}) == 1000
    assert len(generate(1)) == 1000


def test_fast_sim_matches_engine():
    df = _bars()
    eng = signal_trades(df, load_settings(), NIFTY)
    b = build_bars(df, "NIFTY", 5)
    lg, sh = signals(b, Candidate("ema_cross", "none", "-", 5))
    t = simulate(b, lg, sh, ExitCfg("pct", 0.5, 1.0, reverse=True), Rules())
    assert len(t) == len(eng) > 10
    assert list(b.ts[t.entry]) == list(pd.to_datetime(eng["entry_time"]))
    eng_pts = np.where(eng.direction == "LONG", eng.exit_price - eng.entry_price, eng.entry_price - eng.exit_price)
    assert np.allclose(t.points, eng_pts, atol=0.06)        # engine rounds fills to the 0.05 tick


def test_signals_have_no_lookahead():
    df = _bars(days=6, seed=3)
    cut = df.index[300]
    base_full = build_bars(df, "NIFTY", 5)
    bumped = df.copy()
    bumped.loc[bumped.index > cut, ["open", "high", "low", "close"]] *= 1.03
    base_bump = build_bars(bumped, "NIFTY", 5)
    idx = np.flatnonzero(base_full.ts <= cut)
    for fam in FAMILIES:
        a = FAMILIES[fam](base_full)
        b = FAMILIES[fam](base_bump)
        for x, y in zip(a, b):
            assert np.array_equal(np.nan_to_num(x[idx]), np.nan_to_num(y[idx])), fam


def test_resample_session_aligned():
    df = _bars(days=2)
    r = resample(df, 15)
    assert r.index[0].strftime("%H:%M") == "09:15" and r.index[1].strftime("%H:%M") == "09:30"
    assert len(r) == 2 * 25
    first = df.iloc[:3]
    assert r.iloc[0]["high"] == first["high"].max() and r.iloc[0]["close"] == first["close"].iloc[-1]


def test_rules_reduce_trading():
    df = _bars(days=12, seed=5)
    b = build_bars(df, "NIFTY", 5)
    lg, sh = signals(b, Candidate("ema_cross", "none", "-", 5))
    ex = ExitCfg("pct", 0.5, 1.0, reverse=True)
    base = simulate(b, lg, sh, ex, Rules())
    capped = simulate(b, lg, sh, ex, Rules(max_trades_per_day=1))
    assert len(capped) < len(base)
    assert max(np.bincount(b.day[capped.entry])) == 1
    cool = simulate(b, lg, sh, ex, Rules(cooldown_bars_after_loss=6))
    assert len(cool) <= len(base)
    for k in range(len(cool) - 1):
        if cool.points[k] < 0:
            assert cool.entry[k + 1] - cool.exit[k] >= 6
    late = [b.minute[i] for i in base.entry]
    assert max(late) < 15 * 60


def test_stop_checked_first_and_square_off():
    idx = pd.date_range("2026-10-05 09:15", periods=75, freq="5min")
    c = np.full(75, 100.0)
    df = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 0.0}, index=idx)
    df.iloc[30, df.columns.get_loc("high")] = 102.0      # both target and stop inside one bar
    df.iloc[30, df.columns.get_loc("low")] = 98.0
    b = build_bars(df, "X", 5)
    lg = np.zeros(75, bool); lg[25] = True
    t = simulate(b, lg, np.zeros(75, bool), ExitCfg("pct", 1.0, 1.0), Rules())
    assert t.reason == ["stop_loss"] and t.exit_px[0] == pytest.approx(99.0)
    lg = np.zeros(75, bool); lg[40] = True
    t = simulate(b, lg, np.zeros(75, bool), ExitCfg("pct", 5.0, 5.0), Rules())
    assert t.reason == ["square_off"] and b.minute[t.exit[0]] == 15 * 60 + 15


def test_pbo_noise_vs_planted_edge():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (80, 50))
    assert 0.25 < pbo_cscv(noise)["pbo"] < 0.75
    planted = noise.copy()
    planted[:, 7] += 1.0                                   # one candidate truly better everywhere
    assert pbo_cscv(planted)["pbo"] < 0.1
