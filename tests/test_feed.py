from datetime import datetime, timedelta

from trading_bot.feed import CandleBuilder, ReplayTickSource, TickRecorder, generate_synthetic_ticks
from trading_bot.feed.angel_ws import parse_message
from trading_bot.models import Tick

T0 = datetime(2026, 1, 5, 9, 15, 0)


def _tick(sec: float, price: float, qty: int = 1) -> Tick:
    return Tick(T0 + timedelta(seconds=sec), "1", price, qty)


def test_candle_builder_aggregates_and_closes_on_next_bucket():
    b = CandleBuilder(60)
    assert b.on_tick(_tick(1, 100, 5)) == []
    assert b.on_tick(_tick(20, 103, 5)) == []
    assert b.on_tick(_tick(59.9, 101, 5)) == []
    done = b.on_tick(_tick(61, 102, 5))
    assert len(done) == 1
    c = done[0]
    assert (c.start, c.open, c.high, c.low, c.close, c.volume, c.ticks) == (T0, 100, 103, 100, 101, 15, 3)
    assert b.current.start == T0 + timedelta(minutes=1)


def test_candle_builder_drops_late_ticks_and_flushes():
    b = CandleBuilder(60)
    b.on_tick(_tick(5, 100))
    b.on_tick(_tick(65, 101))          # closes 09:15 bucket
    assert b.on_tick(_tick(30, 99)) == []   # late tick for closed bucket
    # current candle is 09:16:00-09:17:00; default grace is 1s
    assert b.flush(T0 + timedelta(seconds=120.5)) is None        # within grace
    flushed = b.flush(T0 + timedelta(seconds=121.5))
    assert flushed is not None and flushed.close == 101
    assert b.on_tick(_tick(100, 50)) == []  # late for flushed bucket too
    assert b.current is None


def test_volume_from_cumulative_when_qty_missing():
    b = CandleBuilder(60)
    b.on_tick(Tick(T0, "1", 100, 0, 1000))
    b.on_tick(Tick(T0 + timedelta(seconds=10), "1", 100, 0, 1300))
    assert b.current.volume == 300


def test_recorder_and_replay_round_trip(tmp_path):
    rec = TickRecorder(tmp_path)
    for i in range(5):
        rec.write("AAA-EQ", Tick(T0 + timedelta(seconds=i * 2), "11", 100 + i, 1, i))
        rec.write("BBB-EQ", Tick(T0 + timedelta(seconds=i * 2 + 1), "22", 200 + i, 1, i))
    rec.close()
    src = ReplayTickSource([tmp_path])
    assert src.symbols == ["AAA-EQ", "BBB-EQ"]
    assert src.tokens() == {"AAA-EQ": "11", "BBB-EQ": "22"}
    seq = list(src)
    assert len(seq) == 10
    assert [s for s, _ in seq[:2]] == ["AAA-EQ", "BBB-EQ"]
    assert all(a[1].ts <= b[1].ts for a, b in zip(seq, seq[1:]))


def test_synthetic_ticks(tmp_path):
    path = generate_synthetic_ticks(tmp_path, ticks_per_minute=5, end_time="09:30")
    ticks = [t for _, t in ReplayTickSource([path])]
    assert len(ticks) > 50
    assert ticks[0].ts.date().isoformat() == "2026-01-05"


def test_parse_ws_message():
    tick = parse_message({"token": "3045", "last_traded_price": 81050,
                          "exchange_timestamp": 1767584700000,
                          "last_traded_quantity": 10, "volume_trade_for_the_day": 5000})
    assert tick.token == "3045" and tick.ltp == 810.5 and tick.qty == 10
    assert parse_message({"bad": 1}) is None


class _FrozenFeed:
    """Says it is connected but sends no prices (what a dropped line looked like on 22 Dec 2026)."""

    def __init__(self):
        import threading
        self.connected = threading.Event()
        self.stopped = False

    def start(self, on_tick):
        self.connected.set()

    def stop(self):
        self.stopped = True


def _live_runner(settings, market_open):
    from dataclasses import replace

    from trading_bot.broker.mock import MockBroker
    from trading_bot.execution.live_runner import LiveRunner
    from trading_bot.models import Instrument
    from trading_bot.risk.kill_switch import KillSwitch

    settings = replace(settings, session=replace(settings.session, market_open=market_open))
    return LiveRunner(settings, "ema_crossover", {"fast": 3, "slow": 8}, [Instrument("AAA-EQ", "7")],
                      MockBroker(settings.costs), KillSwitch(None))


def test_session_ends_when_a_connected_feed_goes_silent(no_cost_settings):
    from datetime import time
    feed = _FrozenFeed()
    runner = _live_runner(no_cost_settings, time(0, 0))
    runner.run_live(feed, time(23, 59, 59), poll_seconds=0.01, max_silent_seconds=0.1)
    assert runner.ended_early and feed.stopped


def test_silence_before_the_market_opens_is_fine(no_cost_settings):
    from datetime import time
    runner = _live_runner(no_cost_settings, time(23, 59, 59))
    stop = (datetime.now() + timedelta(seconds=0.5)).time()
    runner.run_live(_FrozenFeed(), stop, poll_seconds=0.01, max_silent_seconds=0.1)
    assert not runner.ended_early


def test_feed_reports_disconnected_when_the_library_gives_up(monkeypatch):
    import sys
    import types

    from trading_bot.feed.angel_ws import AngelTickFeed

    class FakeSocket:
        def __init__(self, *a):
            pass

        def subscribe(self, *a):
            pass

        def connect(self):
            self.on_open(None)
            self.on_error("Max retry attempt reached", "Connection closed")      # and on_close is never called

        def close_connection(self):
            pass

    monkeypatch.setitem(sys.modules, "SmartApi", types.ModuleType("SmartApi"))
    monkeypatch.setitem(sys.modules, "SmartApi.smartWebSocketV2", types.SimpleNamespace(SmartWebSocketV2=FakeSocket))
    broker = types.SimpleNamespace(jwt_token="x", feed_token="x", api_key="x", client_code="x")
    feed = AngelTickFeed(broker, [])
    feed.start(lambda t: None)
    feed._thread.join(2)
    assert not feed.connected.is_set() and feed.last_error == "Connection closed"


def test_feed_does_not_reconnect_after_stop(monkeypatch):
    import sys
    import threading
    import types

    from trading_bot.feed.angel_ws import AngelTickFeed

    connects = []

    class FakeSocket:
        """Like the real library: a closed socket ends in _on_error, which connects again."""

        def __init__(self, *a):
            self.closed = threading.Event()

        def subscribe(self, *a):
            pass

        def connect(self):
            connects.append(1)
            self.closed.clear()
            self.on_open(None)
            self.closed.wait(5)
            self._on_error(None, "close handler crashed")

        def _on_error(self, wsapp, error):
            if len(connects) < 3:
                self.connect()

        def close_connection(self):
            self.closed.set()

    monkeypatch.setitem(sys.modules, "SmartApi", types.ModuleType("SmartApi"))
    monkeypatch.setitem(sys.modules, "SmartApi.smartWebSocketV2", types.SimpleNamespace(SmartWebSocketV2=FakeSocket))
    broker = types.SimpleNamespace(jwt_token="x", feed_token="x", api_key="x", client_code="x")
    feed = AngelTickFeed(broker, [])
    feed.start(lambda t: None)
    assert feed.connected.wait(2)
    feed._ws.close_connection()                 # a drop we did not ask for: reconnect
    for _ in range(100):
        if len(connects) == 2:
            break
        threading.Event().wait(0.02)
    assert len(connects) == 2
    feed.stop()                                 # our own shutdown: stay down
    feed._thread.join(2)
    assert not feed._thread.is_alive() and len(connects) == 2 and not feed.connected.is_set()
