"""The paper command from start to finish, with a pretend broker and price feed."""
import argparse
import threading
from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from trading_bot import __main__ as cli
from trading_bot.config import RiskConfig, load_settings
from trading_bot.execution import live_runner as LR
from trading_bot.execution.schedule import MarketClosed
from trading_bot.models import Instrument, Position, Tick, Trade
from trading_bot.risk.kill_switch import KillSwitch
from trading_bot.storage import SqliteJournal

INST = Instrument("NIFTYTEST", "1", "NFO", 65, 0.05, "FUT")


class Broker:
    today_has_prices = True
    asked = []

    def __init__(self, *a, **k): ...
    def connect(self): ...
    def close(self, **k): ...

    def get_candles(self, inst, interval, start, end):
        Broker.asked.append((start, end))
        if start.date() == end.date() and not Broker.today_has_prices:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        idx = pd.date_range(end - timedelta(days=1), periods=30, freq="min")
        return pd.DataFrame({c: 100.0 for c in ("open", "high", "low", "close", "volume")}, idx)


class Feed:
    def __init__(self, *a):
        self.connected = threading.Event()

    def start(self, put):
        self.connected.set()

    def stop(self): ...


@pytest.fixture
def paper(tmp_path, monkeypatch):
    s = load_settings()
    s = LR.replace(s, db_path=tmp_path / "t.db", status_file=tmp_path / "s.json", kill_switch_file=tmp_path / "k",
                   session=LR.replace(s.session, market_open=time(0, 0)), feed=LR.replace(s.feed, record_ticks=False))
    monkeypatch.setattr(cli, "load_settings", lambda *_: s)
    monkeypatch.setattr(cli, "load_credentials", lambda: None)
    monkeypatch.setattr(cli, "_resolve_instrument", lambda *_: INST)
    monkeypatch.setattr("trading_bot.broker.angelone.AngelOneBroker", Broker)
    monkeypatch.setattr("trading_bot.feed.angel_ws.AngelTickFeed", Feed)
    cfg = tmp_path / "set.yaml"
    cfg.write_text("strategies:\n  - {id: a, strategy: learning_day, params: {mode: daily, home: '" + tmp_path.as_posix() + "'}}\n")
    monkeypatch.setattr(cli, "_prepare_learning", lambda *a: None)
    Broker.today_has_prices, Broker.asked = True, []
    args = argparse.Namespace(config=None, symbols=["FUT:NIFTY"], strategy=None, strategy_set=str(cfg), stop_at="23:59",
                              label="t", multi_day=True)
    return s, args


def end_with(monkeypatch, **flags):
    def run_live(self, feed, stop_at):
        self.ended_early = self.stopped_by_user = False
        for k, v in flags.items():
            setattr(self, k, v)
        return self.finish()
    monkeypatch.setattr(LR.LiveRunner, "run_live", run_live)


def test_ctrl_c_ends_the_whole_forward_test(paper, monkeypatch):
    end_with(monkeypatch, stopped_by_user=True)
    with pytest.raises(KeyboardInterrupt):
        cli._cmd_paper(paper[1])
    start, end = Broker.asked[0]
    assert (end - start).days >= 12                 # enough history for 150 x 15-minute candles


def test_no_prices_anywhere_means_the_market_is_closed(paper, monkeypatch):
    end_with(monkeypatch, ended_early=True)
    real = cli._no_trading_today
    monkeypatch.setattr(cli, "_no_trading_today", lambda a, i: real(a, i, datetime.now().replace(hour=11)))
    assert cli._cmd_paper(paper[1]) == 0            # the exchange has prices: a feed fault, so restart as usual
    Broker.today_has_prices = False
    with pytest.raises(MarketClosed):
        cli._cmd_paper(paper[1])


def test_a_failed_check_is_not_a_holiday():
    class Down:
        def get_candles(self, *a):
            raise RuntimeError("no network")
    assert cli._no_trading_today(Down(), INST, datetime(2026, 12, 24, 11, 0)) is False


def test_a_restart_keeps_todays_limits(paper, monkeypatch):
    s, args = paper
    now = datetime.now().replace(hour=12, minute=0)
    for run, label, day in (("r1", "t", now), ("r2", "other", now), ("r3", "t", now - timedelta(days=1))):
        j = SqliteJournal(s.db_path, run)
        j.start_run("paper", "a", {}, ["NIFTYTEST"], label=label)
        j.on_trade(Trade("NIFTYTEST", "LONG", 65, day, 100.0, day, 90.0, "stop_loss", 50.0, ""))
        j.close()
    seen = []
    monkeypatch.setattr(LR.LiveRunner, "run_live", lambda self, f, t: (seen.append(self), setattr(self, "ended_early", False),
                                                                      setattr(self, "stopped_by_user", False), self.finish())[-1])
    cli._cmd_paper(args)
    r = seen[0]
    assert r.books["a"].risk.trades_today == 1 and r.books["a"].risk.realized_pnl_today == pytest.approx(-700)
    engine = next(iter(r.slots.values())).engine
    assert engine._rules_block(now, 100.0, None) == "strategy max trades per day"


def test_prices_from_before_the_open_or_another_day_are_ignored():
    s = load_settings()
    r = LR.LiveRunner(s, "ema_crossover", {}, [INST], None, KillSwitch(None))
    got = []
    r.process_tick = lambda sym, t: got.append(t.ts)
    today = datetime.now().replace(second=0, microsecond=0)
    for ts in (today.replace(hour=15, minute=30) - timedelta(days=1), today.replace(hour=9, minute=10), today.replace(hour=9, minute=15)):
        r.on_feed_tick(Tick(ts, "1", 100.0))
    assert got == [today.replace(hour=9, minute=15)]


def test_the_paper_command_picks_up_an_open_trade(paper, monkeypatch):
    s, args = paper
    now = datetime.now()
    if now.time() < time(0, 10) or now.time() > time(23, 50):
        pytest.skip("the trade would fall on another day")
    s = LR.replace(s, session=LR.replace(s.session, square_off_at=time(23, 58)))
    monkeypatch.setattr(cli, "load_settings", lambda *_: s)
    monkeypatch.setattr(Broker, "get_candles", lambda self, inst, interval, start, end: pd.DataFrame(
        {c: 100.0 for c in ("open", "high", "low", "close", "volume")},
        pd.date_range(end=pd.Timestamp(end).floor("min"), periods=30, freq="min")))
    j = SqliteJournal(s.db_path, "crashed")
    j.start_run("paper", "a", {}, ["NIFTYTEST"], label="t")
    j.save_open(Position(INST, 1, 65, 100.0, now - timedelta(minutes=6), stop_loss=95.0), now - timedelta(minutes=5))
    j.close()

    def left():
        j = SqliteJournal(s.db_path, "look")
        rows = j.open_trades("t", "a")
        j.close()
        return rows

    end_with(monkeypatch, ended_early=True)         # the feed dies again: still not lost
    cli._cmd_paper(args)
    (run_id, pos, seen_at), = left()
    assert run_id != "crashed" and pos.tags == "recovered" and seen_at > now - timedelta(minutes=2)
    end_with(monkeypatch)                           # a normal end of session closes it
    cli._cmd_paper(args)
    assert left() == []
    j = SqliteJournal(s.db_path, "look2")
    assert j.conn.execute("SELECT COUNT(*), MIN(tags) FROM trades").fetchone() == (1, "recovered")
    j.close()
