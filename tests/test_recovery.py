"""Open paper trades survive a crash (trading_bot/execution/recovery.py)."""
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from trading_bot.config import load_settings
from trading_bot.execution.live_runner import LiveRunner, StrategySpec
from trading_bot.execution.recovery import resume_today, settle_earlier_days
from trading_bot.models import Instrument, Position, Tick
from trading_bot.risk.kill_switch import KillSwitch
from trading_bot.storage import SqliteJournal

INST = Instrument("NIFTYTEST", "1", "NFO", 65, 0.05, "FUT")
DAY = datetime(2026, 12, 23)
SPEC = StrategySpec("a", "scalp_candidate", {"minutes": 5, "lots": 1})


def at(h, m, s=0, day=DAY):
    return day.replace(hour=h, minute=m, second=s)


def start(db, run, label="t"):
    """A session of one strategy, as the paper command sets it up. Returns (runner, slot, trades left open)."""
    j = SqliteJournal(db, run)
    left = {"a": j.open_trades(label, "a")}
    j.start_run("paper", "a", {}, [INST.symbol], label=label)
    r = LiveRunner(load_settings(), None, None, [INST], None, KillSwitch(None), strategies=[SPEC],
                   journal_factory=lambda spec: (j, run))
    r.resume_open = True
    return r, r.book_slot("a"), left


def open_trade(runner, slot, ts=at(10, 0, 5), price=100.0, **kw):
    pos = Position(INST, 1, 65, price, ts, entry_charges=10.0, **{"stop_loss": 95.0, **kw})
    slot.engine.restore_position(pos)
    runner.process_tick(INST.symbol, Tick(ts, "1", price))


def minutes(prices: dict, day=DAY, first=(9, 15), last=(15, 29)):
    """1-minute candles at 100, except for {(h, m): (open, high, low, close)}."""
    idx = pd.date_range(at(*first, day=day), at(*last, day=day), freq="min")
    df = pd.DataFrame({c: 100.0 for c in ("open", "high", "low", "close")}, idx).assign(volume=1)
    for (h, m), ohlc in prices.items():
        df.loc[at(h, m, day=day), ["open", "high", "low", "close"]] = ohlc
    return df


def crash(runner):
    runner.books["a"].journal.conn.close()


def test_trade_carries_on_after_a_crash(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot, target=120.0)
    crash(r)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    now = at(10, 30, 20)
    assert resume_today(r2, left, INST.symbol, minutes({}, last=(10, 30)), now) == [slot]
    pos = slot.engine.position
    assert (pos.entry_price, pos.stop_loss, pos.target, pos.tags) == (100.0, 95.0, 120.0, "recovered")
    assert pos.bars_held == 6 and slot.builder.current.start == at(10, 30)      # 10:00 ... 10:25 closed while away
    assert r2.risk.open_positions == 1 and r2.risk.trades_today == 1 and slot.engine.entries_allowed
    r2.process_tick(INST.symbol, Tick(at(10, 31), "1", 121.0))
    t, = slot.engine.trades
    assert t.exit_reason == "target" and t.entry_time == at(10, 0, 5)
    crash(r2)
    r3, _, left = start(tmp_path / "t.db", "r3")
    assert left == {"a": []}                                                    # closed: nothing left to pick up
    crash(r3)


@pytest.mark.parametrize("candle, price", [((100, 101, 90, 99), 95.0), ((93, 94, 92, 93), 93.0)])
def test_stop_hit_while_away(tmp_path, candle, price):
    """At the stop, or at the open when the price jumped past it."""
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot)
    crash(r)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    resume_today(r2, left, INST.symbol, minutes({(10, 12): candle}, last=(10, 30)), at(10, 30))
    t, = slot.engine.trades
    assert t.exit_time.replace(second=0) == at(10, 12) and t.exit_price == pytest.approx(price, abs=0.1)
    assert t.exit_reason == "stop_loss" and slot.engine.position is None and r2.risk.open_positions == 0
    crash(r2)


def test_prices_from_before_the_trade_do_not_close_it(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot, ts=at(10, 0, 40))
    crash(r)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    resume_today(r2, left, INST.symbol, minutes({(9, 59): (100, 100, 90, 100), (10, 0): (100, 100, 90, 100)},
                                                last=(10, 5)), at(10, 5))
    assert slot.engine.position is not None
    crash(r2)


def test_trailing_stop_keeps_moving_while_away(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot, trail_distance=5.0)
    crash(r)
    up = {(10, m): (110, 110, 110, 110) for m in range(1, 20)}
    r2, slot, left = start(tmp_path / "t.db", "r2")
    resume_today(r2, left, INST.symbol, minutes(up, last=(10, 30)), at(10, 30))
    t, = slot.engine.trades                                  # stop trailed to 105, price fell back to 100 at 10:20
    assert t.exit_reason == "trail_stop" and t.exit_time == at(10, 20) and t.gross_pnl == pytest.approx(0, abs=30)
    crash(r2)


def test_trade_from_another_day_is_closed_on_that_day(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot)
    crash(r)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    today = at(9, 10, day=DAY + timedelta(days=1))
    settle_earlier_days(r2, left, lambda inst, end: pd.DataFrame(), today)
    assert slot.engine.trades == []                          # no prices: keep it for the next session
    settle_earlier_days(r2, left, lambda inst, end: minutes({(15, 15): (103, 103, 103, 103)}), today)
    t, = slot.engine.trades
    assert (t.exit_reason, t.exit_time) == ("square_off", at(15, 15)) and slot.candles == []
    r2.restore_day("a", [], today)
    r2.risk.roll_day(today)
    assert r2.risk.trades_today == 0 and r2.risk.realized_pnl_today == 0        # not today's trade
    crash(r2)


def test_dead_feed_leaves_the_trade_but_ctrl_c_closes_it(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1")
    open_trade(r, slot)
    r.ended_early = True
    r.finish()
    assert slot.engine.trades == []
    crash(r)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    resume_today(r2, left, INST.symbol, minutes({}, last=(10, 5)), at(10, 5))
    r2.finish()
    assert slot.engine.trades[0].exit_reason == "end_of_data"
    crash(r2)


def test_other_tests_are_left_alone(tmp_path):
    r, slot, _ = start(tmp_path / "t.db", "r1", label="another test")
    open_trade(r, slot)
    crash(r)
    r2, _, left = start(tmp_path / "t.db", "r2")
    assert left == {"a": []}
    crash(r2)


def test_killed_process(tmp_path):
    """A real program, killed without warning in the middle of a trade."""
    code = f"""
        import sys, time
        sys.path[:0] = [r"{Path(__file__).parent}", r"{Path(__file__).parents[1]}"]
        import test_recovery as T
        r, slot, _ = T.start(r"{tmp_path / 't.db'}", "r1")
        T.open_trade(r, slot, target=130.0)
        for s in range(6, 50):
            r.process_tick(T.INST.symbol, T.Tick(T.at(10, 0, s), "1", 101.0))
        print("open", flush=True)
        time.sleep(60)
    """
    child = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "open"
    child.kill()
    child.wait(10)
    r2, slot, left = start(tmp_path / "t.db", "r2")
    (_, pos, seen_at), = left["a"]
    assert pos.entry_time == at(10, 0, 5) and at(10, 0, 39) <= seen_at <= at(10, 0, 49)      # saved every 10 s
    resume_today(r2, left, INST.symbol, minutes({}, last=(10, 10)), at(10, 10))
    assert slot.engine.position.target == 130.0
    crash(r2)
