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


def test_pnl_is_combined_by_date_when_days_are_missing():
    from types import SimpleNamespace

    from trading_bot.scalp.lab import _align, common_days
    d = [x.date() for x in pd.bdate_range("2026-10-05", periods=5)]
    a = SimpleNamespace(days=d[:2] + d[3:], trading_days=set(d[:2] + d[3:]))
    b = SimpleNamespace(days=d[1:], trading_days=set(d[1:]))
    days = common_days({"A": a, "B": b})
    assert days == [d[1], d[3], d[4]]
    assert list(_align(np.array([10.0, 11, 13, 14]), a, days)) == [11, 13, 14]
    assert list(_align(np.array([21.0, 22, 23, 24]), b, days)) == [21, 23, 24]


def test_missing_weeks_are_not_treated_as_an_overnight_gap():
    df = _bars(days=12)
    dates = sorted(set(df.index.date))
    cut = df[[x not in dates[2:8] for x in df.index.date]]
    b = build_bars(cut, "NIFTY", 5)
    gaps = b.gap[b.first_of_day]
    assert np.isnan(gaps[0]) and np.isfinite(gaps[1]) and np.isnan(gaps[2]) and np.isfinite(gaps[3])


def test_option_and_futures_pnl_match_single_trade_formulas():
    from trading_bot.broker.costs import order_charges
    from trading_bot.models import Side
    from trading_bot.research.index_derivatives import bs_price, expiry_for
    from trading_bot.scalp.sim import futures_pnl, options_pnl
    df = _bars()
    vix = pd.Series(np.linspace(11, 19, len(df)), index=df.index)
    b = build_bars(df, "NIFTY", 5, vix)
    lg, sh = signals(b, Candidate("ema_cross", "none", "-", 5))
    t = simulate(b, lg, sh, ExitCfg("sl_tp", 1.0, 1.5), Rules())
    costs, days = load_settings().costs, set(df.index.date)
    fut, opt = futures_pnl(b, t, 65, costs), options_pnl(b, t, NIFTY, costs, days)
    assert len(t) > 10
    for n in range(len(t)):
        e, x, side = t.entry_px[n], t.exit_px[n], t.side[n]
        ets, xts = b.ts[t.entry[n]].to_pydatetime(), b.ts[t.exit[n]].to_pydatetime()
        sessions = np.busday_count(ets.date(), expiry_for(ets.date(), NIFTY, days))
        def yrs(ts):
            return (sessions + 0.61 * (930 - ts.hour * 60 - ts.minute) / 375) / 250
        k = round(e / 50) * 50
        a = bs_price(e, k, yrs(ets), b.vix[t.entry[n]] / 100, side > 0) * 1.005
        z = max(bs_price(x, k, yrs(xts), b.vix[t.exit[n]] / 100, side > 0) * 0.995, 0.05)
        want = (z - a) * 65 - order_charges(a * 65, Side.BUY, "OPT", costs).total \
            - order_charges(z * 65, Side.SELL, "OPT", costs).total
        assert opt[n] == pytest.approx(want, abs=0.03)
        want = (x - e) * side * 65 - (e + x) * 0.0002 * 65 - order_charges(e * 65, Side.BUY, "FUT", costs).total \
            - order_charges(x * 65, Side.SELL, "FUT", costs).total
        assert fut[n] == pytest.approx(want, abs=0.03)


def test_random_option_buying_does_not_profit():
    """Guards against a pricing model that hands out free money to intraday option buyers.

    Prices are a random walk exactly as volatile as the VIX says, so coin-flip trades must be worth
    about zero before costs and lose after them. The walk needs many small steps per candle: with
    few big ones, stops fill at the stop price although the market jumped past it."""
    from trading_bot.scalp.candidates import EXITS
    from trading_bot.scalp.sim import options_pnl
    days, steps, sd = 250, 100, 0.14 / np.sqrt(250)
    idx = pd.DatetimeIndex([d + pd.Timedelta(minutes=555 + 5 * k)
                            for d in pd.bdate_range("2025-01-06", periods=days) for k in range(75)])
    costs, dates, net, gross = load_settings().costs, set(idx.date), [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        night = rng.normal(0, sd * np.sqrt(0.39), (days, 1))
        moves = rng.normal(0, sd * np.sqrt(0.61 / 75 / steps), (days, 75 * steps))
        path = 25000 * np.exp(np.cumsum(np.hstack([night, moves]).ravel())).reshape(days, -1)
        o = path[:, :-1:steps]
        inside = path[:, 1:].reshape(days, 75, steps)
        df = pd.DataFrame({"open": o.ravel(), "high": np.maximum(o, inside.max(-1)).ravel(),
                           "low": np.minimum(o, inside.min(-1)).ravel(), "close": inside[..., -1].ravel(),
                           "volume": 0.0}, index=idx)
        b = build_bars(df, "NIFTY", 5, pd.Series(14.0, index=idx))
        u = rng.random(len(b))
        t = simulate(b, u < 0.05, u > 0.95, EXITS["trail1.5"], Rules())
        net.append(options_pnl(b, t, NIFTY, costs, dates))
        gross.append(options_pnl(b, t, NIFTY, costs, dates, slip_pct=0, charge_mult=0))
    net, gross = np.concatenate(net), np.concatenate(gross)
    assert len(net) > 4000
    assert net.mean() < 0
    assert abs(gross.mean()) < 3 * gross.std() / np.sqrt(len(gross))
