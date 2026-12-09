"""Aggregate ticks into fixed-size time candles (e.g. 15s, 60s)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from ..models import Tick


@dataclass
class Candle:
    start: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0
    ticks: int = 0

    def as_dict(self) -> dict:
        return {"open": self.open, "high": self.high, "low": self.low,
                "close": self.close, "volume": self.volume}


class CandleBuilder:
    """One builder per instrument. Buckets are aligned to midnight, so 60s candles
    start at :00 seconds and 300s candles at 09:15, 09:20, ..."""

    def __init__(self, seconds: int, anchor_seconds: int = 0):
        """`anchor_seconds`: bucket origin after midnight, e.g. 33300 (09:15) so 25-minute
        candles start 09:15, 09:40, ... like the research data."""
        if seconds < 1:
            raise ValueError("candle seconds must be >= 1")
        self.seconds = seconds
        self.anchor = anchor_seconds
        self.current: Candle | None = None
        self._last_cum_volume: int | None = None
        self._last_closed_start: datetime | None = None

    def bucket_start(self, ts: datetime) -> datetime:
        midnight = ts.replace(hour=0, minute=0, second=0, microsecond=0)
        elapsed = int((ts - midnight).total_seconds()) - self.anchor
        return midnight + timedelta(seconds=self.anchor + elapsed - elapsed % self.seconds)

    def _tick_volume(self, tick: Tick) -> int:
        if tick.qty:
            return tick.qty
        if tick.volume:
            prev = self._last_cum_volume
            self._last_cum_volume = tick.volume
            if prev is not None and tick.volume >= prev:
                return tick.volume - prev
        return 0

    def on_tick(self, tick: Tick) -> list[Candle]:
        """Feed a tick; returns candles completed by it (0 or 1)."""
        start = self.bucket_start(tick.ts)
        vol = self._tick_volume(tick)
        cur = self.current
        if self._last_closed_start is not None and start <= self._last_closed_start:
            return []  # late tick for an already-closed bucket: drop
        if cur is not None and start < cur.start:
            return []
        completed: list[Candle] = []
        if cur is not None and start > cur.start:
            completed.append(cur)
            self._last_closed_start = cur.start
            cur = None
        if cur is None:
            self.current = Candle(start, tick.ltp, tick.ltp, tick.ltp, tick.ltp, vol, 1)
        else:
            cur.high = max(cur.high, tick.ltp)
            cur.low = min(cur.low, tick.ltp)
            cur.close = tick.ltp
            cur.volume += vol
            cur.ticks += 1
        return completed

    def flush(self, now: datetime | None = None, grace_seconds: float = 1.0) -> Candle | None:
        """Close the current candle if its time is over (no ticks arrived) or if `now` is None."""
        cur = self.current
        if cur is None:
            return None
        if now is not None and now < cur.start + timedelta(seconds=self.seconds + grace_seconds):
            return None
        self.current = None
        self._last_closed_start = cur.start
        return cur
