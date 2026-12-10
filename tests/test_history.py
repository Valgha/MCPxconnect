from datetime import date, datetime, timedelta

import pandas as pd

from trading_bot.data.history import build_csv, download
from trading_bot.models import Instrument

INST = Instrument("Nifty 50", "99926000", "NSE")
HOLIDAY = date(2026, 11, 24)


class FakeAngel:
    """1-min bars per day; a holiday returns no data; first call per day can be rate-limited."""

    def __init__(self, rate_limit_days=(), fail_days=(), bars=375):
        self.calls: list[date] = []
        self.rate_limited = set(rate_limit_days)
        self.fail_days = set(fail_days)
        self.bars = bars

    def __call__(self, inst, interval, start: datetime, end: datetime) -> dict:
        d = start.date()
        self.calls.append(d)
        if d in self.rate_limited:
            self.rate_limited.discard(d)
            return {"status": False, "message": "Access rate exceeded", "errorcode": "AB1004"}
        if d in self.fail_days:
            return {"status": False, "message": "Something went wrong", "errorcode": "AB2001"}
        if d == HOLIDAY:
            return {"status": True, "message": "SUCCESS", "data": []}
        rows = []
        for k in range(self.bars):
            ts = datetime.combine(d, datetime.min.time()) + timedelta(hours=9, minutes=15 + k)
            p = 25000 + k
            rows.append([ts.strftime("%Y-%m-%dT%H:%M:%S+05:30"), p, p + 2, p - 2, p + 1, 0])
        return {"status": True, "message": "SUCCESS", "data": rows}


def _dl(fake, root, start=date(2026, 11, 23), end=date(2026, 11, 29)):
    return download(fake, INST, "NIFTY", "ONE_MINUTE", start, end, root, sleep=lambda s: None)


def test_download_weekdays_holiday_and_rate_limit(tmp_path):
    fake = FakeAngel(rate_limit_days={date(2026, 11, 25)})
    m = _dl(fake, tmp_path)
    days = {k: v for k, v in m.items() if not k.startswith("_")}
    assert sorted(days) == ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]  # no weekend
    assert days["2026-11-24"]["status"] == "empty"
    assert days["2026-11-25"]["status"] == "ok"                     # retried after the rate limit
    assert fake.calls.count(date(2026, 11, 25)) == 2
    assert (tmp_path / "NIFTY" / "ONE_MINUTE" / "raw" / "2026-11-23.json.gz").exists()
    assert m["_meta"]["token"] == "99926000"


def test_resume_skips_saved_days_and_retries_errors(tmp_path):
    fake = FakeAngel(fail_days={date(2026, 11, 26)})
    m = _dl(fake, tmp_path)
    assert m["2026-11-26"]["status"] == "error"
    assert fake.calls.count(date(2026, 11, 26)) == 1               # non-retryable error: no hammering
    fake2 = FakeAngel()
    m2 = _dl(fake2, tmp_path)
    assert fake2.calls == [date(2026, 11, 26)]                      # only the failed day is fetched again
    assert m2["2026-11-26"]["status"] == "ok"


def test_build_csv_merges_and_flags_short_days(tmp_path):
    _dl(FakeAngel(), tmp_path, end=date(2026, 11, 23))
    _dl(FakeAngel(bars=200), tmp_path, start=date(2026, 11, 25), end=date(2026, 11, 25))
    r = build_csv("NIFTY", "ONE_MINUTE", tmp_path, tmp_path / "intraday")
    assert r.csv.name == "NIFTY_1m.csv"
    df = pd.read_csv(r.csv, index_col=0, parse_dates=True)
    assert len(df) == 375 + 200
    assert str(df.index[0]) == "2026-11-23 09:15:00"                 # converted to IST, tz-naive
    assert r.short_days == ["2026-11-25"]
