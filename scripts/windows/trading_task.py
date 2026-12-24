"""What Windows Task Scheduler starts (see register_tasks.ps1). Paper trading only.

    pythonw trading_task.py intraday   today's session of the futures learning model
    pythonw trading_task.py shares     the evening step of the monthly share portfolios

There is no window, so everything printed goes to logs/task_<name>.log.
"""

from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LABEL, SESSIONS = "learning-futures", 60


def days_reported(folder: Path, today: str) -> int:
    """Sessions already finished before today (one report file each)."""
    return sum(1 for f in folder.glob("20??-??-??.md") if f.stem != today)


def intraday(run) -> int:
    done = days_reported(ROOT / "reports" / "forward" / LABEL, f"{datetime.now():%Y-%m-%d}")
    if done >= SESSIONS:
        print(f"The {SESSIONS}-session test is finished; nothing to run")
        return 0
    print(f"Session {done + 1} of {SESSIONS}")
    return run(["forward-run", "--today", "--days", "1", "--symbols", "FUT:NIFTY", "--label", LABEL,
                "--strategy-set", str(ROOT / "config" / "forward_test_learning.yaml")])


def shares(run, sleep=time.sleep, retry_after: float = 300) -> int:
    """Safe to repeat, so one failure (often no network just after waking) gets one more try."""
    from trading_bot.execution.schedule import keep_awake

    def attempt() -> int:
        try:
            return run(["shares-paper", "run"])
        except Exception:  # noqa: BLE001 - logged, then tried once more
            traceback.print_exc()
            return 1

    with keep_awake():
        code = attempt()
        if code:
            print(f"Failed (code {code}); trying once more in {retry_after / 60:.0f} min")
            sleep(retry_after)
            code = attempt()
    return code


JOBS = {"intraday": intraday, "shares": shares}


def main() -> int:
    name = sys.argv[1]
    job = JOBS[name]
    log = ROOT / "logs" / f"task_{name}.log"
    log.parent.mkdir(exist_ok=True)
    if log.exists() and log.stat().st_size > 5_000_000:
        log.replace(log.with_suffix(".old.log"))
    with open(log, "a", encoding="utf-8", errors="replace", buffering=1) as out:
        sys.stdout = sys.stderr = out
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {name} started by Windows")
        try:
            from trading_bot.__main__ import main as run
            code = job(run)
        except Exception:  # noqa: BLE001 - nobody sees a crash without a window
            traceback.print_exc()
            code = 1
        print(f"===== {datetime.now():%Y-%m-%d %H:%M:%S} {name} ended, code {code}")
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    return code


if __name__ == "__main__":
    sys.exit(main())
