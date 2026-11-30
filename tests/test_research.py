import math

import numpy as np
import pandas as pd
import pytest

from trading_bot.config import CostConfig
from trading_bot.research import indicators as ind
from trading_bot.research.catalog import build_catalog
from trading_bot.research.daily_data import clean_daily
from trading_bot.research.evaluate import deflated_sharpe, expected_max_sharpe
from trading_bot.research.portfolio import PortfolioConfig, simulate

FREE = PortfolioConfig(slippage_pct=0, dp_charge=0, costs=CostConfig(brokerage_per_order=0, multiplier=0))


def _daily(prices, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(prices))
    p = np.asarray(prices, float)
    return pd.DataFrame({"open": p, "high": p * 1.01, "low": p * 0.99, "close": p,
                         "volume": 1000.0}, index=idx)


def _random_walk(n=600, seed=0, start=100.0):
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))


def test_catalog_has_100_unique_sourced_strategies():
    cat = build_catalog()
    assert len(cat) == 100
    assert len({s.id for s in cat}) == 100
    assert all(s.source for s in cat)


def test_every_strategy_runs_and_returns_binary_positions():
    data = {f"S{i}": _daily(_random_walk(seed=i)) for i in range(4)}
    data["NIFTYBEES"] = _daily(_random_walk(seed=10))
    data["GOLDBEES"] = _daily(_random_walk(seed=11))
    for spec in build_catalog():
        pos = spec.positions(data)
        vals = set(np.unique(pos.to_numpy()))
        assert vals <= {0.0, 1.0}, spec.id


def test_signals_have_no_lookahead():
    """Changing a future price must not change past positions."""
    prices = _random_walk(400, seed=3)
    base = _daily(prices)
    bumped = base.copy()
    bumped.iloc[-1, :4] *= 1.5
    for spec in build_catalog():
        if spec.panel:
            continue
        a = spec.fn(base, **spec.params).iloc[:-1]
        b = spec.fn(bumped, **spec.params).iloc[:-1]
        pd.testing.assert_series_equal(a, b, check_names=False, obj=spec.id)


def test_hold_helpers():
    idx = pd.RangeIndex(8)
    e = pd.Series([0, 1, 0, 0, 0, 1, 0, 0], index=idx).astype(bool)
    x = pd.Series([0, 0, 0, 1, 0, 0, 0, 0], index=idx).astype(bool)
    assert ind.hold_between(e, x).tolist() == [0, 1, 1, 0, 0, 1, 1, 1]
    assert ind.hold_for(e, 2).tolist() == [0, 1, 1, 0, 0, 1, 1, 0]


def test_simulate_buy_and_hold_matches_price_without_costs():
    prices = np.linspace(100, 200, 300)
    data = {"A": _daily(prices)}
    pos = pd.DataFrame({"A": 1.0}, index=data["A"].index)
    res = simulate(data, pos, PortfolioConfig(capital=10_000, max_positions=1, slippage_pct=0,
                                              dp_charge=0, costs=CostConfig(brokerage_per_order=0, multiplier=0)))
    # buys on day 2's open (signal at day 1 close), whole shares only
    entry = prices[1]
    qty = math.floor(10_000 / (entry * 1.002))
    expected = 10_000 - qty * entry + qty * prices[-1]
    assert res.metrics["final_value"] == pytest.approx(expected, abs=0.01)   # metrics round to paise


def test_simulate_whole_shares_and_costs():
    data = {"EXPENSIVE": _daily(np.full(50, 20_000.0)), "CHEAP": _daily(np.full(50, 100.0))}
    pos = pd.DataFrame(1.0, index=data["CHEAP"].index, columns=["EXPENSIVE", "CHEAP"])
    pos.iloc[25:] = 0.0
    res = simulate(data, pos, PortfolioConfig(capital=10_000, max_positions=2))
    assert [t["symbol"] for t in res.trades] == ["CHEAP"]       # can't afford one EXPENSIVE share
    t = res.trades[0]
    assert t["pnl"] < 0 and t["charges"] > 20                    # flat price: costs + DP charge
    assert res.metrics["final_value"] == pytest.approx(10_000 + t["pnl"], abs=0.01)


def test_clean_daily_removes_reverting_spike_and_cuts_at_gap():
    p = np.full(40, 100.0)
    p[10:12] = 10.0          # bad split adjustment that reverts
    df, notes = clean_daily(_daily(p))
    assert len(df) == 38 and "spike" in notes[0]
    q = np.concatenate([np.full(20, 300.0), np.full(20, 100.0)])   # unadjusted 1:3 split
    df2, notes2 = clean_daily(_daily(q))
    assert len(df2) == 20 and "gap" in notes2[-1]


def test_deflated_sharpe_behaviour():
    sr0 = expected_max_sharpe(0.001, 100)
    assert sr0 > 0
    strong = deflated_sharpe(0.15, sr0, 2500, 0.0, 3.0)
    weak = deflated_sharpe(0.02, sr0, 2500, 0.0, 3.0)
    assert strong > 0.95 > weak
    assert expected_max_sharpe(0.001, 1) == 0.0
