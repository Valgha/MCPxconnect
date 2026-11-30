import pandas as pd
import pytest

from trading_bot.models import SignalAction
from trading_bot.strategies import available_strategies, create_strategy


def _closes(values):
    idx = pd.date_range("2026-01-05 09:15", periods=len(values), freq="5min")
    return pd.DataFrame({"open": values, "high": values, "low": values,
                         "close": values, "volume": 1}, index=idx)


def test_registry():
    assert "ema_crossover" in available_strategies()
    with pytest.raises(ValueError):
        create_strategy("nope")
    with pytest.raises(ValueError):
        create_strategy("ema_crossover", {"fast": 10, "slow": 5})
    with pytest.raises(ValueError):
        create_strategy("ema_crossover", {"typo": 1})


def test_ema_cross_signals():
    strat = create_strategy("ema_crossover", {"fast": 2, "slow": 4, "allow_short": False})
    df = strat.prepare(_closes([10] * 6 + [12, 14, 16] + [8, 6, 4]))
    ups = df.index[df["cross_up"]]
    downs = df.index[df["cross_down"]]
    assert len(ups) == 1 and len(downs) == 1 and ups[0] < downs[0]

    assert strat.on_bar(df.loc[ups[0]], 0).action is SignalAction.ENTER_LONG
    assert strat.on_bar(df.loc[ups[0]], 1) is None          # already long
    assert strat.on_bar(df.loc[downs[0]], 1).action is SignalAction.EXIT
    assert strat.on_bar(df.loc[downs[0]], 0) is None        # flat, shorts disabled


def test_ema_short_when_allowed():
    strat = create_strategy("ema_crossover", {"fast": 2, "slow": 4, "allow_short": True})
    df = strat.prepare(_closes([10] * 6 + [8, 6, 4]))
    down = df.index[df["cross_down"]][0]
    assert strat.on_bar(df.loc[down], 0).action is SignalAction.ENTER_SHORT


def test_exit_levels():
    strat = create_strategy("ema_crossover", {"stop_loss_pct": 1.0, "target_pct": 2.0})
    assert strat.exit_levels(1, 100) == pytest.approx((99, 102))
    assert strat.exit_levels(-1, 100) == pytest.approx((101, 98))
