"""Pick up open paper trades after a crash, a power cut, a dead feed or a sleeping computer.

While a trade is open the runner keeps saving it (table `open_trades`, at least every few seconds). The
next session finds what was left behind and replays the minutes it missed, from the broker's 1-minute
history, through the same candles and exit rules as live prices. No new trade is entered for the past.

  * left open earlier today: carries on, unless the missed prices would have closed it
  * left open on another day: closed as that day would have ended it (intraday trades never stay overnight)

A stop reached while the bot was away is filled at the stop price, as the backtests do. That is what a stop
order resting at the broker would get; the bot has none yet, so with real money the result could be worse.
These trades carry the tag "recovered".
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

from ..models import Instrument, Position, Tick

log = logging.getLogger(__name__)

Saved = dict[str, list[tuple[str, Position, datetime]]]        # strategy id -> (run_id, trade, last seen)


def resume(runner, slot, run_id: str, pos: Position, seen_at: datetime, minutes: pd.DataFrame,
           until: datetime) -> None:
    """Put `pos` back into `slot` and run it through `minutes` from `seen_at` to `until`."""
    engine, book = slot.engine, slot.book
    if "recovered" not in pos.tags:
        pos.tags = f"{pos.tags} recovered".strip()
    book.journal.adopt_open(run_id, pos, seen_at)
    engine.restore_position(pos)

    cut = seen_at.replace(second=0, microsecond=0) + timedelta(minutes=1)
    minutes = minutes.sort_index()
    runner.preload_history(slot.instrument.symbol, minutes[minutes.index < cut], now=seen_at, slots=[slot])
    engine.entries_allowed = False
    try:
        rest = minutes[(minutes.index >= cut - timedelta(minutes=1)) & (minutes.index < cut)]
        if len(rest):                   # of the minute it stopped in, only the close is surely unseen
            slot.last_price, slot.last_ts = float(rest["close"].iloc[-1]), max(seen_at, min(cut, until))
            engine.on_tick(slot.last_ts, slot.last_price)
        for ts, bar in minutes[(minutes.index >= cut) & (minutes.index <= until)].iterrows():
            _minute(runner, slot, ts.to_pydatetime(), until, *(float(bar[k]) for k in ("open", "high", "low", "close")))
    finally:
        engine.entries_allowed = True
        engine.drop_pending()
    if engine.position is not None:
        runner.save_open(slot, max(seen_at, slot.last_ts or seen_at), force=True)


def _minute(runner, slot, ts: datetime, until: datetime, o: float, h: float, l: float, c: float) -> None:
    engine, end = slot.engine, min(ts + timedelta(seconds=59), until)
    for candle in slot.builder.on_tick(Tick(ts, slot.instrument.token, o)):
        runner._on_candle(slot, candle)
    engine.execute_pending(ts, o)
    engine.on_tick(ts, o)
    engine.check_range(ts, o, h, l)
    for price in (h, l, c):
        slot.builder.on_tick(Tick(end, slot.instrument.token, price))
    engine.on_tick(end, c)
    slot.last_price, slot.last_ts = c, end


def settle_earlier_days(runner, saved: Saved, fetch: Callable[[Instrument, datetime], pd.DataFrame],
                        now: datetime) -> None:
    """Close trades left open on a previous day. `fetch(instrument, end)` gives 1-minute history up to `end`."""
    square_off = runner.settings.session.square_off_at
    for sid, rows in saved.items():
        for run_id, pos, seen_at in rows:
            if seen_at.date() >= now.date():
                continue
            slot = runner.book_slot(sid)
            day_end = datetime.combine(seen_at.date(), datetime.max.time())
            try:
                minutes = fetch(pos.instrument, day_end)
            except Exception as exc:  # noqa: BLE001 — an old trade must not stop today's session
                log.error("%s: can't get prices to close the trade left open on %s (%s); will try again next session",
                          sid, seen_at.date(), exc)
                continue
            if minutes.empty or minutes.index.max() < datetime.combine(seen_at.date(), square_off):
                log.error("%s: no closing prices for the trade left open on %s; will try again next session",
                          sid, seen_at.date())
                continue
            resume(runner, slot, run_id, pos, seen_at, minutes, day_end)
            _report(slot, pos, seen_at)
            slot.reset()


def resume_today(runner, saved: Saved, symbol: str, minutes: pd.DataFrame, now: datetime) -> list:
    """Carry on with trades left open earlier today. Returns their slots (already preloaded)."""
    done = []
    for sid, rows in saved.items():
        for run_id, pos, seen_at in rows:
            if seen_at.date() != now.date() or pos.instrument.symbol != symbol:
                continue
            slot = runner.book_slot(sid, symbol)
            resume(runner, slot, run_id, pos, seen_at, minutes, now)
            _report(slot, pos, seen_at)
            done.append(slot)
    return done


def _report(slot, pos: Position, seen_at: datetime) -> None:
    what = (f"{slot.book.spec.id}: {'LONG' if pos.side > 0 else 'SHORT'} {pos.quantity} {pos.instrument.symbol} from "
            f"{pos.entry_time:%d %b %H:%M:%S} @ {pos.entry_price:.2f}, last seen {seen_at:%d %b %H:%M:%S}")
    if slot.engine.position is not None:
        log.warning("Recovered open trade, carrying on. %s", what)
    else:
        t = slot.engine.trades[-1]
        log.warning("Recovered trade, closed while away at %s @ %.2f (%s), net %.2f. %s",
                    t.exit_time, t.exit_price, t.exit_reason, t.net_pnl, what)
