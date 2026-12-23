import gzip
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from trading_bot.execution.strategy_set import load_strategy_set
from trading_bot.config import ROOT
from trading_bot.research import learning_day as D
from trading_bot.scalp.data import build_bars
from trading_bot.strategies import create_strategy


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """About 130 sessions of made-up index minutes, written like the real files."""
    root = tmp_path_factory.mktemp("intraday")
    days = pd.bdate_range("2025-10-01", periods=130)
    ts = pd.DatetimeIndex([d + pd.Timedelta(minutes=555 + 5 * k) for d in days for k in range(75)])
    for i, name in enumerate(("NIFTY", "SENSEX")):
        c = 20000 * np.exp(np.cumsum(np.random.default_rng(i).normal(0, 0.0006, len(ts))))
        o = np.r_[c[0], c[:-1]]
        pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c, "volume": 0},
                     ts.rename("timestamp")).to_csv(root / f"{name}_1m.csv")
    pd.DataFrame({k: 14.0 + np.sin(np.arange(len(ts)) / 500) for k in ("open", "high", "low", "close")} | {"volume": 0},
                 ts.rename("timestamp")).to_csv(root / "INDIAVIX_1m.csv")
    return root


@pytest.fixture(scope="module")
def models(data, tmp_path_factory):
    home = tmp_path_factory.mktemp("models")
    return home, D.learn(data, home, ["daily", "yearly"], 0.0005, workers=1, say=lambda s: None)


def test_yearly_model_only_knows_earlier_years(models):
    _, m = models
    assert m["yearly"].trained_through.year == 2025 and m["daily"].trained_through.year == 2026
    assert m["yearly"].facts_date == m["daily"].facts_date


def test_live_forecast_equals_the_backtest_forecast(data, models, tmp_path):
    """The strategy sees only its rolling window and yesterday's facts; it must reproduce the batch numbers."""
    E, X, bars, _ = D.load_examples(data)
    m = models[1]["yearly"]
    b = bars["NIFTY"]
    f = pd.DataFrame({"open": b.o, "high": b.h, "low": b.l, "close": b.c, "volume": 0.0}, b.ts)
    e = E[E["inst"] == "NIFTY"]
    for i in (e["i"].iloc[-60], e["i"].iloc[-31], e["i"].iloc[-3]):
        row = e.index[e["i"] == i][0]
        m.facts = {k: X.loc[row, k] for k in D.DAILY}
        m.facts_date = b.ts[b.ts.normalize() < b.ts[i].normalize()][-1].date()
        m.save(D.model_path(tmp_path, "yearly"))
        s = create_strategy("learning_day", {"mode": "yearly", "home": str(tmp_path)})
        live = s.prepare(f.iloc[i + 1 - D.WINDOW:i + 1])["forecast"].iloc[-1]
        assert live == pytest.approx(m.forecast(X.loc[[row]])[0], abs=1e-6)


def test_no_trade_when_the_model_is_out_of_date(data, models):
    home, m = models
    idx = pd.DatetimeIndex([d + pd.Timedelta(minutes=555 + 15 * k) for d in pd.bdate_range("2026-06-01", periods=5) for k in range(25)])
    df = pd.DataFrame({c: 100.0 + np.arange(len(idx)) for c in ("open", "high", "low", "close", "volume")}, idx)
    s = create_strategy("learning_day", {"home": str(home)})
    bar = s.prepare(df).iloc[-1]
    assert np.isnan(bar["forecast"]) and s.on_bar(bar, 0) is None


def test_signals_and_stop():
    s = create_strategy("learning_day")
    bar = pd.Series({"forecast": -0.002, "hurdle": 0.001})
    assert s.on_bar(bar, 0).action.value.endswith("SHORT") and s.on_bar(bar, -1) is None
    assert s.on_bar(pd.Series({"forecast": 0.0009, "hurdle": 0.001}), 0) is None
    assert s.exit_plan(-1, 25000).stop == pytest.approx(25250) and s.rules.max_trades_per_day == 1


def test_it_writes_a_diary_then_learns_the_new_day(data, tmp_path):
    src = pd.read_csv(data / "NIFTY_1m.csv", index_col=0, parse_dates=True)
    cut = src.index.normalize().unique()[-2]
    part = tmp_path / "part"
    part.mkdir()
    for n in ("NIFTY", "SENSEX", "INDIAVIX"):
        d = pd.read_csv(data / f"{n}_1m.csv", index_col=0, parse_dates=True)
        d[d.index < cut].to_csv(part / f"{n}_1m.csv")
    a = D.learn(part, tmp_path / "home", ["daily"], 0.0005, workers=1, say=lambda s: None)["daily"]
    b = D.learn(data, tmp_path / "home", ["daily"], 0.0005, workers=1, say=lambda s: None)["daily"]
    diary = pd.read_csv(tmp_path / "home" / "diary.csv")
    assert len(diary) == 2 and set(diary["learned_through"]) == {str(a.trained_through)}
    assert b.trained_through > a.trained_through and b.examples > a.examples


def test_new_days_are_appended_once(tmp_path):
    intra, raw = tmp_path / "i", tmp_path / "h" / "NIFTY" / "ONE_MINUTE" / "raw"
    intra.mkdir(), raw.mkdir(parents=True)
    (intra / "NIFTY_1m.csv").write_text("timestamp,open,high,low,close,volume\n2026-12-21 15:29:00,1,1,1,1,0\n")
    for d in ("2026-12-21", "2026-12-22"):
        (raw / f"{d}.json.gz").write_bytes(gzip.compress(json.dumps({"data": [[f"{d}T09:15:00+05:30", 1, 2, 1, 2, 0]]}).encode()))
    assert [D.append_new_days(tmp_path / "h", intra, "NIFTY") for _ in range(2)] == [1, 0]
    df = pd.read_csv(intra / "NIFTY_1m.csv", index_col=0, parse_dates=True)
    assert df.index[-1] == pd.Timestamp("2026-12-22 09:15") and len(df) == 2


def test_the_paper_set_loads():
    s = load_strategy_set(ROOT / "config" / "forward_test_learning.yaml")
    assert [x.params["mode"] for x in s] == ["daily", "yearly"]
