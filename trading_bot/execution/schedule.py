"""Run paper sessions day after day (multi-day forward test).

Each trading day (Mon-Fri): wait until `start`, run one session until `end`, then wait for the
next day. A session that crashes before `end` is restarted after `retry_delay` (e.g. a dropped
connection or a failed login), up to `max_restarts` times per day. Exchange holidays aren't
known here: on a holiday the session simply sees no ticks and records no trades.
"""

from __future__ import annotations

import logging
import time as _time
from collections.abc import Callable
from datetime import datetime, time, timedelta

log = logging.getLogger(__name__)


def next_session(now: datetime, start: time, end: time) -> tuple[datetime, datetime]:
    """The session running now (if before `end` on a weekday) or the next weekday's session."""
    day = now.date()
    while True:
        s, e = datetime.combine(day, start), datetime.combine(day, end)
        if day.weekday() < 5 and now < e:
            return s, e
        day += timedelta(days=1)


def run_days(session: Callable[[datetime], None], days: int, start: time, end: time,
             clock: Callable[[], datetime] = datetime.now,
             sleep: Callable[[float], None] = _time.sleep,
             retry_delay: float = 60.0, max_restarts: int = 20,
             after_day: Callable[[datetime], None] | None = None) -> int:
    """Run `session(session_end)` on `days` trading days. Returns the number of days run."""
    done = 0
    while done < days:
        s, e = next_session(clock(), start, end)
        wait = (s - clock()).total_seconds()
        if wait > 0:
            log.info("Next session %s - %s (waiting %.0f min)", s, e.time(), wait / 60)
            print(f"Waiting for the next session: {s:%a %d %b %H:%M} (day {done + 1} of {days})", flush=True)
            while (left := (s - clock()).total_seconds()) > 0:
                sleep(min(left, 300))
        restarts = 0
        while clock() < e:
            try:
                session(e)
            except KeyboardInterrupt:
                raise
            except Exception:  # noqa: BLE001 — keep the forward test alive
                log.exception("Session failed")
            if clock() >= e - timedelta(seconds=30):
                break
            restarts += 1
            if restarts > max_restarts:
                log.error("Too many restarts today; skipping to the next session")
                break
            log.warning("Session ended early at %s; restarting in %.0fs (restart %d)", clock(), retry_delay, restarts)
            sleep(retry_delay)
        done += 1
        if after_day is not None:
            try:
                after_day(e)
            except Exception:  # noqa: BLE001
                log.exception("End-of-day report failed")
    return done
