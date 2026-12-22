import numpy as np
import pandas as pd
import pytest

from trading_bot.research.regimes import CASH, excess_returns, market_type, positions, rotation


def _closes(n=900, seed=0, drift=0.0003):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n))), pd.bdate_range("2020-01-01", periods=n))


def test_positions_never_use_future_prices():
    c = _closes()
    cut = 700
    changed = c.copy()
    changed.iloc[cut:] *= 1.3
    for (name, a), b in zip(positions(c).items(), positions(changed).values()):
        assert np.allclose(a.iloc[:cut], b.iloc[:cut]), name


def test_signal_is_filled_one_day_later_and_pays_costs():
    c = pd.Series([100.0, 100, 110, 121, 121, 121], pd.bdate_range("2026-01-05", periods=6))
    want = pd.Series([1.0, 0, 0, 0, 0, 0], c.index)            # decided at close 0, filled at close 1, sold at close 2
    r = excess_returns(c, want, cost=0.001)
    assert r.iloc[2] == pytest.approx(0.10 - CASH - 0.001)
    assert r.iloc[3] == pytest.approx(-0.001)
    assert r.iloc[[0, 1, 4, 5]].abs().sum() == 0


def test_market_type_labels():
    days = pd.bdate_range("2024-01-01", periods=300)
    wiggle = 0.004 * np.where(np.arange(300) % 2, 1, -1)
    for drift, want in ((0.002, "bull"), (0.0, "sideways"), (-0.002, "bear")):
        c = pd.Series(100 * np.exp(np.cumsum(drift + wiggle)), days)
        assert market_type(c).iloc[-1] == want


def test_rotation_moves_to_cash_when_everything_falls():
    names = ("NIFTYBEES", "JUNIORBEES", "BANKBEES", "GOLDBEES")
    closes = pd.DataFrame({n: 100 * 0.999 ** np.arange(500) for n in names}, pd.bdate_range("2024-01-01", periods=500))
    r = rotation(closes)["hold strongest ETF by 126-day return, cash if all falling"]
    assert r.iloc[200:].abs().sum() == 0
