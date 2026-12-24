"""Run paper sessions day after day (multi-day forward test).

Each trading day (Mon-Fri): wait until `start`, run one session until `end`, then wait for the
next day. A session that crashes before `end` is restarted after `retry_delay` (e.g. a dropped
connection or a failed login), up to `max_restarts` times per day. Known holidays (config/events.yaml)
are skipped. On any other day the exchange is shut, the session raises MarketClosed. Neither counts
as a trading day.
"""

from __future__ import annotations

import logging
import threading
import time as _time
from collections.abc import Callable, Collection
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path

log = logging.getLogger(__name__)


class MarketClosed(Exception):
    """The exchange has no trading today (a holiday missing from config/events.yaml)."""


def load_holidays(path: Path) -> set[date]:
    """Dates marked `kind: holiday` in config/events.yaml."""
    import yaml

    events = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("events") or []
    return {date.fromisoformat(str(e["date"])[:10]) for e in events if e.get("kind") == "holiday"}


@contextmanager
def keep_awake(renew_seconds: float = 30.0):
    """Stop Windows going to sleep from inactivity while this runs. It is released on exit and changes no
    settings. Closing the lid or choosing Sleep still puts the computer to sleep.

    The request is renewed all the time: on 2026-12-23 one made only once was gone after a short sleep, and
    the computer then slept through 98 minutes of trading."""
    import ctypes

    continuous, system_required = 0x80000000, 0x00000001
    kernel = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel is None:
        log.warning("Can't keep this computer awake; if it sleeps, sessions will be missed")
        yield False
        return
    ready, stop, held = threading.Event(), threading.Event(), False

    def hold() -> None:                     # Windows ties the request to the thread that makes it
        nonlocal held
        held = bool(kernel.SetThreadExecutionState(continuous | system_required))
        ready.set()
        while not stop.wait(renew_seconds):
            before = kernel.SetThreadExecutionState(continuous | system_required)
            if not before & system_required:
                log.warning("The keep-awake request had been dropped (did the computer sleep?); renewed")
        kernel.SetThreadExecutionState(continuous)

    thread = threading.Thread(target=hold, name="keep-awake", daemon=True)
    thread.start()
    ready.wait(5)
    if not held:
        log.warning("Can't keep this computer awake; if it sleeps, sessions will be missed")
    try:
        yield held
    finally:
        stop.set()
        thread.join(5)


def next_session(now: datetime, start: time, end: time,
                 holidays: Collection[date] = ()) -> tuple[datetime, datetime]:
    """The session running now (if before `end` on a trading day) or the next trading day's session."""
    day = now.date()
    while True:
        s, e = datetime.combine(day, start), datetime.combine(day, end)
        if day.weekday() < 5 and day not in holidays and now < e:
            return s, e
        day += timedelta(days=1)


def run_days(session: Callable[[datetime], None], days: int, start: time, end: time,
             clock: Callable[[], datetime] = datetime.now,
             sleep: Callable[[float], None] = _time.sleep,
             retry_delay: float = 60.0, max_restarts: int = 20,
             after_day: Callable[[datetime], None] | None = None,
             holidays: Collection[date] = (), today_only: bool = False) -> int:
    """Run `session(session_end)` on `days` trading days. Returns the number of days run.
    With `today_only` it returns instead of waiting for a later day (Windows starts it again then)."""
    done, first_day = 0, clock().date()
    while done < days:
        s, e = next_session(clock(), start, end, holidays)
        if today_only and s.date() != first_day:
            log.info("No session left today (%s)", first_day)
            break
        wait = (s - clock()).total_seconds()
        if wait > 0:
            log.info("Next session %s - %s (waiting %.0f min)", s, e.time(), wait / 60)
            print(f"Waiting for the next session: {s:%a %d %b %H:%M} (day {done + 1} of {days})", flush=True)
            while (left := (s - clock()).total_seconds()) > 0:
                sleep(min(left, 300))
        late = (clock() - s).total_seconds() / 60
        if late > 5:
            log.warning("Session starts %.0f min late (was the computer asleep or this program not running?)", late)
        restarts, closed = 0, False
        while clock() < e:
            try:
                session(e)
            except KeyboardInterrupt:
                raise
            except MarketClosed as exc:
                log.warning("%s; waiting for the next trading day (this day is not counted)", exc)
                closed = True
                while (left := (e - clock()).total_seconds()) > 0:
                    sleep(min(left, 300))
                break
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
        if closed:
            continue
        done += 1
        if after_day is not None:
            try:
                after_day(e)
            except Exception:  # noqa: BLE001
                log.exception("End-of-day report failed")
    return done
