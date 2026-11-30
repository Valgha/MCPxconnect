"""Record every live tick to CSV: <tick_dir>/<YYYY-MM-DD>/<SYMBOL>.csv

These files can be replayed later (`python -m trading_bot replay`) for realistic,
tick-level scalping backtests.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import IO

from ..models import Tick

HEADER = ["ts", "token", "ltp", "qty", "volume"]


class TickRecorder:
    def __init__(self, tick_dir: Path, flush_every: int = 200):
        self.tick_dir = Path(tick_dir)
        self.flush_every = flush_every
        self._files: dict[tuple[str, str], tuple[IO, csv.writer]] = {}
        self._count = 0

    def _writer(self, day: str, symbol: str):
        key = (day, symbol)
        if key not in self._files:
            path = self.tick_dir / day / f"{symbol}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            fh = path.open("a", newline="", encoding="utf-8")
            writer = csv.writer(fh)
            if new:
                writer.writerow(HEADER)
            self._files[key] = (fh, writer)
        return self._files[key][1]

    def write(self, symbol: str, tick: Tick) -> None:
        day = tick.ts.strftime("%Y-%m-%d")
        self._writer(day, symbol).writerow(
            [tick.ts.isoformat(sep=" ", timespec="milliseconds"), tick.token,
             tick.ltp, tick.qty, tick.volume]
        )
        self._count += 1
        if self._count % self.flush_every == 0:
            self.flush()

    def flush(self) -> None:
        for fh, _ in self._files.values():
            fh.flush()

    def close(self) -> None:
        for fh, _ in self._files.values():
            fh.close()
        self._files.clear()
