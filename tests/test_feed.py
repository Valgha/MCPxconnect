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
