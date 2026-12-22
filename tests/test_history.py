from datetime import date, datetime, timedelta

import pandas as pd

from trading_bot.data.history import REQUEST_GAP_SECONDS, build_csv, download, last_complete_day
from trading_bot.models import Instrument

INST = Instrument("Nifty 50", "99926000", "NSE")
HOLIDAY = date(2026, 11, 24)


class FakeAngel:
    """1-min bars for every weekday in the requested range; a holiday has none."""

    def __init__(self, first_replies=(), bars=375, cap=8000):
        self.calls: list[tuple[date, date]] = []
        self.first_replies = list(first_replies)      # errors returned/raised before real data
        self.bars, self.cap = bars, cap

    def __call__(self, inst, interval, start: datetime, end: datetime) -> dict:
        self.calls.append((start.date(), end.date()))
        if self.first_replies:
            r = self.first_replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        rows, d = [], start.date()
        while d <= end.date():
            if d.weekday() < 5 and d != HOLIDAY:
                for k in range(self.bars):
                    ts = datetime.combine(d, datetime.min.time()) + timedelta(hours=9, minutes=15 + k)
                    p = 25000 + k
                    rows.append([ts.strftime("%Y-%m-%dT%H:%M:%S+05:30"), p, p + 2, p - 2, p + 1, 0])
            d += timedelta(days=1)
        return {"status": True, "message": "SUCCESS", "data": rows[-self.cap:]}


def _dl(fake, root, start=date(2026, 11, 23), end=date(2026, 11, 29)):
    return download(fake, INST, "NIFTY", "ONE_MINUTE", start, end, root, sleep=lambda s: None)


def _days(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


RATE_LIMITS = [{"status": False, "message": "Too many requests", "errorcode": "AB1021"},
               Exception("b'Access denied because of exceeding access rate'")]


def test_one_request_covers_the_week_with_holiday_and_rate_limits(tmp_path):
    fake = FakeAngel(first_replies=RATE_LIMITS)
    m = _dl(fake, tmp_path)
    days = _days(m)
    assert sorted(days) == ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]  # no weekend
    assert days["2026-11-24"]["status"] == "empty"
    assert all(v["rows"] == 375 for k, v in days.items() if k != "2026-11-24")
    assert fake.calls == [(date(2026, 11, 23), date(2026, 11, 27))] * 3      # 2 rate limits, then the data
    assert (tmp_path / "NIFTY" / "ONE_MINUTE" / "raw" / "2026-11-23.json.gz").exists()
    assert m["_meta"]["token"] == "99926000"


def test_resume_skips_saved_days_and_retries_errors(tmp_path):
    _dl(FakeAngel(), tmp_path, end=date(2026, 11, 25))
    bad = FakeAngel(first_replies=[{"status": False, "message": "Something went wrong", "errorcode": "AB2001"}])
    m = _dl(bad, tmp_path)
    assert m["2026-11-26"]["status"] == "error" and len(bad.calls) == 1      # not a rate limit: no hammering
    again = FakeAngel()
    m = _dl(again, tmp_path)
    assert again.calls == [(date(2026, 11, 26), date(2026, 11, 27))]         # only the failed days
    assert m["2026-11-26"]["status"] == "ok"


def test_long_ranges_stay_under_the_bar_cap(tmp_path):
    fake = FakeAngel()
    days = _days(_dl(fake, tmp_path, start=date(2026, 1, 1), end=date(2026, 6, 30)))
    assert all((b - a).days < 28 for a, b in fake.calls) and len(fake.calls) == 7
    assert {v["rows"] for v in days.values()} == {375}                       # nothing cut off or missed
    assert len(days) == len(pd.bdate_range("2026-01-01", "2026-06-30"))


def test_reply_at_the_cap_is_an_error_not_saved_as_complete(tmp_path):
    days = _days(_dl(FakeAngel(bars=2100), tmp_path, end=date(2026, 11, 27)))
    assert {v["status"] for v in days.values()} == {"error"}
    assert not list((tmp_path / "NIFTY" / "ONE_MINUTE" / "raw").glob("*.gz"))


def test_today_counts_only_after_the_close():
    assert last_complete_day(datetime(2026, 12, 22, 11, 0)) == date(2026, 12, 21)
    assert last_complete_day(datetime(2026, 12, 22, 16, 0)) == date(2026, 12, 22)


def test_build_csv_merges_and_flags_short_days(tmp_path):
    _dl(FakeAngel(), tmp_path, end=date(2026, 11, 23))
    _dl(FakeAngel(bars=200), tmp_path, start=date(2026, 11, 25), end=date(2026, 11, 25))
    r = build_csv("NIFTY", "ONE_MINUTE", tmp_path, tmp_path / "intraday")
    assert r.csv.name == "NIFTY_1m.csv"
    df = pd.read_csv(r.csv, index_col=0, parse_dates=True)
    assert len(df) == 375 + 200
    assert str(df.index[0]) == "2026-11-23 09:15:00"                 # converted to IST, tz-naive
    assert r.short_days == ["2026-11-25"]


def test_request_gap_respects_official_limits(tmp_path):
    waits: list[float] = []
    download(FakeAngel(), INST, "NIFTY", "ONE_MINUTE", date(2026, 11, 25), date(2026, 11, 27), tmp_path,
             sleep=waits.append)
    assert waits == [REQUEST_GAP_SECONDS]
    assert 60 / REQUEST_GAP_SECONDS <= 40 and 3600 / REQUEST_GAP_SECONDS <= 2000


def test_rate_limit_exception_is_retried_other_errors_are_not():
    import pytest

    from trading_bot.broker.angelone import _retry_when_rate_limited

    waits, answers = [], [Exception("b'Access denied because of exceeding access rate'"), {"status": True}]

    def call():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    assert _retry_when_rate_limited(call, sleep=waits.append) == {"status": True} and waits == [2]
    answers[:] = [Exception("no network")]
    with pytest.raises(Exception, match="no network"):
        _retry_when_rate_limited(call, sleep=waits.append)
    assert waits == [2]
