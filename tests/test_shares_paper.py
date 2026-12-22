from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from trading_bot.config import CostConfig
from trading_bot.execution import shares_paper as SP
from trading_bot.models import Instrument
from trading_bot.research import shares_live as L

DAYS = pd.bdate_range("2026-12-01", "2027-02-12")


def _bars(px, days=DAYS, open_=None):
    px = np.broadcast_to(np.asarray(px, float), len(days)).copy()
    return pd.DataFrame({"open": px if open_ is None else open_, "high": px, "low": px, "close": px, "volume": 1000.0}, days)


def test_select_keeps_good_holdings_and_skips_unaffordable():
    s = pd.Series({"A": 5, "B": 4, "C": 3, "D": 2, "E": 1.0})
    px = pd.Series({"A": 100, "B": 9999, "C": 100, "D": 100, "E": 100})
    assert SP.select(s, {"D"}, px, 1000, n=2, keep=4) == ["D", "A"]
    assert SP.select(s, {"E"}, px, 1000, n=2, keep=4) == ["A", "C"]


def test_fill_charges_and_never_overspends():
    p = SP.Portfolio(30_000, 30_000)
    bars = {k: _bars(px) for k, px in {"A": 101, "B": 333, "C": 47}.items()}
    SP.fill(p, ["A", "B", "C"], bars, DAYS[0], CostConfig(), n=3)
    fees = sum(t["charges"] for t in p.trades)
    assert len(p.holdings) == 3 and p.cash >= 0 and fees > 0
    slip = sum(t["qty"] * p.holdings[t["share"]]["px"] * SP.SLIPPAGE for t in p.trades)
    assert p.value() == pytest.approx(30_000 - fees - slip, abs=1)
    SP.fill(p, ["A", "B"], bars, DAYS[1], CostConfig(), n=3)
    sale = p.trades[-1]
    assert sale["side"] == "SELL" and sale["share"] == "C" and sale["charges"] > SP.DEPOSITORY_FEE


def test_a_share_that_does_not_trade_is_kept():
    p = SP.Portfolio(0, 1000, {"X": {"qty": 5, "px": 100.0, "date": str(DAYS[0].date())}})
    SP.fill(p, [], {"X": _bars(100, DAYS[:3])}, DAYS[5], CostConfig(), n=1)
    assert p.holdings["X"]["qty"] == 5 and "did not trade" in p.notes[0]


def test_split_and_split_off_do_not_look_like_losses():
    p = SP.Portfolio(0, 2000, {"SPL": {"qty": 10, "px": 100.0, "date": str(DAYS[0].date())},
                               "OFF": {"qty": 10, "px": 100.0, "date": str(DAYS[0].date())}})
    off = np.where(np.arange(len(DAYS)) < 3, 100.0, 50.0)
    SP.roll_forward(p, {"SPL": _bars(50), "OFF": _bars(off, open_=off)}, DAYS[5])       # broker halved SPL's history
    assert p.holdings["SPL"]["qty"] == 20 and p.value() == pytest.approx(2000)
    q = SP.Portfolio(0, 1000, {"BAD": {"qty": 10, "px": 100.0, "date": str(DAYS[0].date())}})
    o = off.copy(); o[3] = 95.0
    SP.roll_forward(q, {"BAD": _bars(off, open_=o)}, DAYS[5])
    assert q.value() == pytest.approx(500)


def test_month_end_detection():
    s = DAYS[DAYS <= "2026-12-31"]
    assert SP.month_is_over(s, date(2026, 12, 31), set()) == s[-1]
    assert SP.month_is_over(s[s <= "2026-12-30"], date(2026, 12, 30), set()) is None
    assert SP.month_is_over(s[s <= "2026-12-30"], date(2026, 12, 30), {date(2026, 12, 31)}) == s[-2]
    mid = DAYS[DAYS <= "2027-01-12"]
    assert SP.month_is_over(mid, date(2027, 1, 12), set()) == pd.Timestamp("2026-12-31")


def test_live_bars_resume_and_report_problems(tmp_path):
    calls = []

    def fetch(inst, interval, lo, hi):
        calls.append(inst.symbol)
        if inst.symbol == "BAD":
            return {"status": False, "message": "Invalid token"}
        return {"status": True, "data": [["2026-12-01T00:00:00+05:30", 1, 2, 1, 2, 10], ["2026-12-03T00:00:00+05:30", 1, 2, 1, 3, 10]]}

    inst = {k: Instrument(k, "1") for k in ("A", "BAD")}
    b = L.LiveBars(tmp_path)
    prob = b.update(fetch, inst, ["A", "BAD", "GONE"], date(2026, 12, 2), sleep=lambda s: None)
    assert set(prob) == {"BAD", "GONE"} and list(b.bars("A")["close"]) == [2.0]          # nothing after `through`
    L.LiveBars(tmp_path).update(fetch, inst, ["A"], date(2026, 12, 2), sleep=lambda s: None)
    assert calls == ["A", "BAD"]


def test_splice_rescales_for_a_split_and_rejects_mismatches():
    old, new = pd.bdate_range("2026-08-03", "2026-10-26"), pd.bdate_range("2026-09-01", "2026-11-30")
    rng = np.random.default_rng(0)
    full = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (90, 3)), 0)), pd.bdate_range("2026-08-03", periods=90), list("ABC"))
    panel = {c: full.loc[old] for c in ("close", "open", "raw_close")} | {"turnover": full.loc[old] * 10}
    lc = full.reindex(new).copy()
    lc["B"] /= 2
    lc["C"] = rng.uniform(50, 150, len(new))
    out, bad = L.splice(panel, {"close": lc, "open": lc, "volume": lc * 0 + 10})
    assert set(bad) == {"C"}
    pd.testing.assert_series_equal(out["close"]["B"], full["B"].loc[:new[-1]] / 2, check_freq=False)
    assert not out["close"].index.duplicated().any()


def test_evening_cycle_fills_only_after_the_picks_were_written(tmp_path, monkeypatch):
    live = L.LiveBars(tmp_path / "live")
    names = [f"S{i}" for i in range(40)]
    feed = {k: _bars(100 + i) for i, k in enumerate(names)} | {"NIFTY500": _bars(20000), "NIFTY50": _bars(25000)}

    def signal(self, live_, update, end, now, month, say):
        update(names)
        self.meta["pending"] = {"month": month, "prices_to": str(end.date()), "written": now.isoformat(),
                                "targets": {p: names[:30] for p in SP.PORTFOLIOS}}
        self.meta["signals"].append({"month": month, "prices_to": str(end.date()), "targets": self.meta["pending"]["targets"]})

    monkeypatch.setattr(SP.SharesPaper, "_signal", signal)

    def evening(day):
        def update(keys):
            for k in keys:
                b = feed[k][feed[k].index <= day]
                b.rename_axis("date").reset_index().to_parquet(live.dir / f"{k}.parquet")
            return {}
        sp = SP.SharesPaper(tmp_path, CostConfig(), capital=300_000)
        return sp, sp.run_once(live, update, datetime.combine(pd.Timestamp(day).date(), datetime.min.time()).replace(hour=17),
                               pd.Timestamp(day).date())

    assert evening("2026-12-22")[1]["did"] == []                       # mid-month: nothing, and November is not used
    sp, r = evening("2026-12-31")
    assert "new picks" in r["did"][0] and not sp.books["learning"].trades
    sp, r = evening("2026-12-31")                                      # a second run the same evening changes nothing
    assert r["did"] == [] and not sp.books["learning"].trades
    sp, r = evening("2027-01-05")                                      # computer was off on 1 and 4 January
    b = sp.books["learning"]
    assert {t["date"] for t in b.trades} == {"2027-01-01"} and len(b.holdings) == 30
    assert [m["date"] for m in b.marks] == ["2027-01-01", "2027-01-04", "2027-01-05"]
    n = len(b.trades)
    sp, r = evening("2027-01-29")
    assert len(sp.meta["signals"]) == 2 and len(sp.books["learning"].trades) == n
    assert "Orders waiting" in sp.report()


def test_the_module_cannot_place_orders():
    from pathlib import Path
    for m in (SP, L):
        assert "place_order" not in Path(m.__file__).read_text(encoding="utf-8")


def test_last_months_forecasts_are_scored_once_the_outcome_is_known(tmp_path):
    sp = SP.SharesPaper(tmp_path, CostConfig())
    names = [f"S{i}" for i in range(250)]
    move = pd.Series(np.linspace(-0.2, 0.2, 250), names)
    pd.DataFrame({"learning": move * 2, "strong_steady": -move}).to_csv(sp.home / "forecasts" / "2026-12.csv")
    sp.meta["signals"] = [{"month": "2026-12", "prices_to": "2026-12-31",
                           "targets": {"learning": names[-30:], "strong_steady": names[:30]}}]
    d, end = pd.Timestamp("2026-12-31"), pd.Timestamp("2027-02-26")
    idx = pd.MultiIndex.from_product([[d], names], names=["date", "key"])
    sp._learn_from_mistakes(pd.DataFrame({"fwd": np.nan}, idx), pd.Timestamp("2027-01-29"))
    assert sp.meta["skill"] == []                                       # outcome not known yet
    for _ in range(2):
        sp._learn_from_mistakes(pd.DataFrame({"fwd": move.to_numpy()}, idx), end)
    (rec,) = sp.meta["skill"]
    assert rec["learning"]["skill"] == 1.0 and rec["strong_steady"]["skill"] == -1.0
    assert rec["learning"]["picks_pct"] > 15 and len(rec["learning"]["worst"]) == 3
    assert "right and wrong" in sp.report()
