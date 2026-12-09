from datetime import datetime, time, timedelta

from trading_bot.execution.schedule import next_session, run_days

START, END = time(9, 10), time(15, 20)


def test_next_session():
    tue = datetime(2026, 12, 1, 11, 28)
    assert next_session(tue, START, END) == (datetime(2026, 12, 1, 9, 10), datetime(2026, 12, 1, 15, 20))
    after = datetime(2026, 12, 1, 15, 25)
    assert next_session(after, START, END)[0] == datetime(2026, 12, 2, 9, 10)
    fri_eve = datetime(2026, 12, 4, 18, 0)
    assert next_session(fri_eve, START, END)[0] == datetime(2026, 12, 7, 9, 10)   # Monday
    sat = datetime(2026, 12, 5, 10, 0)
    assert next_session(sat, START, END)[0] == datetime(2026, 12, 7, 9, 10)


class FakeClock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)


def test_run_days_waits_runs_and_skips_weekend():
    clock = FakeClock(datetime(2026, 12, 3, 11, 0))          # Thursday, mid-session
    sessions, reports = [], []

    def session(end):
        sessions.append((clock.now, end))
        clock.now = end                                     # session runs to the end

    n = run_days(session, 3, START, END, clock=clock, sleep=clock.sleep,
                 after_day=lambda e: reports.append(e.date()))
    assert n == 3
    assert [s[0] for s in sessions] == [datetime(2026, 12, 3, 11, 0),     # joined today's session
                                        datetime(2026, 12, 4, 9, 10),     # Friday
                                        datetime(2026, 12, 7, 9, 10)]     # Monday
    assert len(reports) == 3


def test_run_days_restarts_crashed_session():
    clock = FakeClock(datetime(2026, 12, 1, 9, 10))
    calls = []

    def session(end):
        calls.append(clock.now)
        if len(calls) < 3:
            clock.now += timedelta(minutes=30)
            raise RuntimeError("feed dropped")
        clock.now = end

    assert run_days(session, 1, START, END, clock=clock, sleep=clock.sleep, retry_delay=60) == 1
    assert len(calls) == 3
    assert calls[1] == datetime(2026, 12, 1, 9, 41)          # crashed at 9:40, restarted 60s later


def test_run_days_gives_up_after_max_restarts():
    clock = FakeClock(datetime(2026, 12, 1, 9, 10))
    calls = []

    def session(end):
        calls.append(1)
        clock.now += timedelta(seconds=1)
        raise RuntimeError("login failed")

    run_days(session, 1, START, END, clock=clock, sleep=clock.sleep, retry_delay=10, max_restarts=3)
    assert len(calls) == 4
