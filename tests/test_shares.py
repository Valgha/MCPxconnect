import numpy as np
import pandas as pd

from trading_bot.research import shares as S


def _panel(days=900, n=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=days)
    r = rng.normal(0.0003, 0.02, (days, n))
    c = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), idx, [f"S{i}" for i in range(n)])
    return c, pd.DataFrame(1e7, idx, c.columns)


def test_nothing_uses_the_future():
    c, tv = _panel()
    ends = S.month_ends(c.index)
    cut = ends[30]
    c2 = c.copy()
    c2.loc[c2.index > cut] *= np.random.default_rng(1).uniform(0.5, 2, c2.loc[c2.index > cut].shape)
    a, b = (S.features(x, tv, tv * 0 + 50, x, ends) for x in (c, c2))
    for k in a:
        pd.testing.assert_frame_equal(a[k].loc[:cut], b[k].loc[:cut])
    pd.testing.assert_frame_equal(S.universe(c, tv, ends, 20).loc[:cut], S.universe(c2, tv, ends, 20).loc[:cut])


def test_trades_the_day_after_the_signal():
    c, _ = _panel()
    ends = S.month_ends(c.index)
    f = S.forward_returns(c, ends)
    i, j = c.index.get_loc(ends[3]) + 1, c.index.get_loc(ends[4]) + 1
    assert np.isclose(f.iloc[3]["S0"], c["S0"].iloc[j] / c["S0"].iloc[i] - 1)


def test_a_collapsed_dead_company_costs_money():
    c, _ = _panel()
    c.iloc[400:, 0] = c.iloc[399, 0] * 0.3
    c.iloc[500:, 0] = np.nan
    ends = S.month_ends(c.index)
    f = S.forward_returns(c, ends)
    assert np.isclose(f["S0"].loc[c.index[440]:].min(), -0.5)
    assert f["S0"].loc[c.index[530]:].abs().max() == 0


def test_demerger_gap_removed_but_a_crash_during_the_day_stays():
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.DataFrame({"SPLITOFF": [100, 100, 52, 53.0], "FRAUD": [100, 100, 40, 38.0]}, idx)
    open_ = pd.DataFrame({"SPLITOFF": [100, 100, 50, 52.0], "FRAUD": [100, 100, 95, 39.0]}, idx)
    adj, hits = S.remove_demerger_gaps(close, open_)
    assert [k for _, k in hits] == ["SPLITOFF"]
    assert np.isclose(adj["SPLITOFF"].iloc[2] / adj["SPLITOFF"].iloc[1], 1.04)
    assert np.isclose(adj["FRAUD"].iloc[2] / adj["FRAUD"].iloc[1], 0.4)


def test_costs_and_perfect_foresight():
    c, tv = _panel()
    ends = S.month_ends(c.index)
    f, m = S.forward_returns(c, ends), S.universe(c, tv, ends, 40)
    m = m[m.any(axis=1)]
    best = S.simulate(f.reindex(m.index), m, f, n=5, keep=5)
    assert best["net"].mean() > 0.05
    assert (best["gross"] - best["net"]).iloc[0] > 0.0037
    flat = S.simulate(f.reindex(m.index) * 0, m, f, n=40, keep=40)
    assert flat["turnover"].iloc[1:].mean() < 0.1
